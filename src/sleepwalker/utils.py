# unified_logger.py
from __future__ import annotations

import inspect
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
import yaml
from tqdm import tqdm


# (Pretty-print) Number of learnable parameters for PyTorch models
def count_parameters(model: torch.nn.Module, pretty: bool = True) -> int | str:
    def pretty_int(n: int) -> str:
        if n >= 1_000_000_000:
            v = n / 1_000_000_000
            s = f"{v:.3g}b"
        elif n >= 1_000_000:
            v = n / 1_000_000
            s = f"{v:.3g}m"
        elif n >= 1_000:
            v = n / 1_000
            s = f"{v:.3g}k"
        else:
            s = str(n)
        return s

    def count_recursive(module: torch.nn.Module) -> int:
        total_params = 0

        for child in module.children():
            child_params = count_recursive(child)
            total_params += child_params

        if list(module.children()) == []:  # if module has no children, it's a layer
            for param in module.parameters():
                total_params += param.numel()

        return total_params

    p = count_recursive(model)
    if pretty:
        return pretty_int(p)
    return p

# ---------------------------
# Level-aware formatter
# ---------------------------

class LevelAwareFormatter(logging.Formatter):
    def __init__(self, fmt_info: str, fmt_other: str, datefmt: str | None = None) -> None:
        super().__init__(datefmt=datefmt)
        self._fmt_info = logging.Formatter(fmt_info, datefmt=datefmt)
        self._fmt_other = logging.Formatter(fmt_other, datefmt=datefmt)

    def format(self, record: logging.LogRecord) -> str:
        if record.levelno == logging.INFO:
            return self._fmt_info.format(record)
        return self._fmt_other.format(record)

# ---------------------------
# Context (label stack)
# ---------------------------

@dataclass
class LogContext:
    labels: list[str] = field(default_factory=list)

    def push(self, label: str) -> None:
        self.labels.append(label)

    def pop(self) -> None:
        if self.labels:
            self.labels.pop()

    def as_str(self) -> str:
        return " | ".join(self.labels)


# ---------------------------
# Progress protocol
# ---------------------------

@runtime_checkable
class Progress(Protocol):
    def advance(self, n: int = 1) -> None: ...
    def set_description(self, desc: str) -> None: ...
    def get_description(self) -> str: ...
    def status(self, message: str, level: str = "INFO") -> None: ...
    def close(self) -> None: ...


class NullProgress:
    def advance(self, n: int = 1) -> None: pass
    def close(self) -> None: pass
    def set_description(self, desc: str) -> None: pass
    def get_description(self) -> str: return ""
    def status(self, message: str, level: str = "INFO") -> None: pass


class TqdmProgress:
    def __init__(self, total: int, desc: str, leave: bool, formatter: logging.Formatter) -> None:
        self._pbar = tqdm(total=total, desc=desc, leave=leave)
        self._formatter = formatter
        self.total = total
        self.consumed = 0

    def format_with_fmt(self, msg: str, level: str = "INFO") -> str:
        frame = inspect.currentframe().f_back.f_back
        filename = os.path.basename(frame.f_code.co_filename)
        lineno = frame.f_lineno
        record = logging.LogRecord(
            name="UnifiedLogger.progress",
            level=getattr(logging, level.upper(), logging.INFO),
            pathname=filename,
            lineno=lineno,
            msg=msg,
            args=(),
            exc_info=None,
        )
        return self._formatter.format(record)

    def get_description(self) -> str:
        return self._pbar.desc

    def set_description(self, desc: str) -> None:
        formatted = self.format_with_fmt(desc)
        self._pbar.set_description_str(formatted)
        self._pbar.refresh()

    def status(self, message: str, level: str = "INFO") -> None:
        formatted = self.format_with_fmt(message, level)
        self._pbar.set_description_str(formatted)
        self._pbar.refresh()

    def advance(self, n: int = 1) -> None:
        n = min(n, self.total - self.consumed)
        self._pbar.update(n)
        self.consumed += n

    def close(self) -> None:
        self._pbar.close()


# ---------------------------
# Sink interface
# ---------------------------

class Sink:
    def start(self, run_name: str | None,
              params: dict[str, Any] | None, tags: dict[str, Any] | None) -> None: ...
    def end(self, status: str = "FINISHED") -> None: ...
    def event(self, level: str, message: str, context: str) -> None: ...
    def metric(self, name: str, value: float, step:int, context: str) -> None: ...
    def metrics(self, values: dict[str, float], step: int, context: str) -> None: pass
    def hparams(self, values: dict[str, Any], context: str) -> None: ...
    def figure(self, name: str, figure: Any, context: str) -> None: ...
    def artifact(self, path: str | Path, dest: str | None, context: str) -> None: ...
    def progress(self, total: int, desc: str, leave: bool, formatter: logging.Formatter) -> Progress:
        return NullProgress()
    def batch_received(self, batch: Any, context: str) -> None:
        """Observe a delivered batch; sinks that do not inspect batches may ignore it."""


# ---------------------------
# StdLogSink (console + file)
# ---------------------------

class ConsoleTqdmHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            try:
                tqdm.write(msg)
            except Exception:  # noqa: BLE001
                sys.stderr.write(msg + "\n")
        except Exception:  # noqa: BLE001
            self.handleError(record)


class StdLogSink(Sink):
    def batch_received(self, batch: dict[str, Any], context: str) -> None:
        pass

    def __init__(self, path: str, formatter: logging.Formatter) -> None:
        self._logger = logging.getLogger(f"UnifiedLogger.stdout.{id(self)}")
        self._logger.propagate = False
        self._logger.setLevel(logging.DEBUG)
        self._formatter = formatter
        self._file_handler: logging.FileHandler | None = None
        self._path: str | None = None

        # Console
        ch = ConsoleTqdmHandler()
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)
        self._logger.addHandler(ch)

        self.set_path(path)

    def set_path(self, path: str) -> None:
        if self._file_handler is not None:
            self._logger.removeHandler(self._file_handler)
            self._file_handler.close()

        fh = logging.FileHandler(path, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(self._formatter)
        self._logger.addHandler(fh)
        self._file_handler = fh
        self._path = path

    def get_path(self) -> str | None:
        return self._path

    def start(self, run_name: str | None, params: dict[str, Any] | None, tags: dict[str, Any] | None) -> None: pass
    def end(self, status: str = "FINISHED") -> None: pass

    def event(self, level: str, message: str, context: str) -> None:
        frame = inspect.currentframe().f_back.f_back
        filename = os.path.basename(frame.f_code.co_filename)
        lineno = frame.f_lineno
        lr = self._logger.makeRecord(
            name=self._logger.name,
            level=getattr(logging, level.upper(), logging.INFO),
            fn=filename,
            lno=lineno,
            msg=message,
            args=(),
            exc_info=None
        )
        self._logger.handle(lr)

    def metric(self, name: str, value: float, step:int, context: str) -> None: pass
    def metrics(self, values: dict[str, float], step: int, context: str) -> None: pass
    def hparams(self, values: dict[str, Any], context: str) -> None: pass
    def figure(self, name: str, figure: Any, context: str) -> None: pass
    def artifact(self, path: str | Path, dest: str | None, context: str) -> None: pass
    def progress(self, total: int, desc: str, leave: bool, formatter: logging.Formatter) -> Progress:
        return NullProgress()


# ---------------------------
# TqdmSink
# ---------------------------

class TqdmSink(Sink):
    def batch_received(self, batch: dict[str, Any], context: str) -> None:
        pass

    def __init__(self, default_leave: bool = False, formatter: logging.Formatter | None = None) -> None:
        self._default_leave = default_leave
        self._formatter = formatter or logging.Formatter("%(message)s")

    def start(self, run_name: str | None, params: dict[str, Any] | None, tags: dict[str, Any] | None) -> None: pass
    def end(self, status: str = "FINISHED") -> None: pass
    def event(self, level: str, message: str, context: str) -> None: pass
    def metric(self, name: str, value: float, step: int, context: str) -> None: pass
    def hparams(self, values: dict[str, Any], context: str) -> None: pass
    def figure(self, name: str, figure: Any, context: str) -> None: pass
    def artifact(self, path: str | Path, dest: str | None, context: str) -> None: pass
    def metrics(self, values: dict[str, float], step: int, context: str) -> None: pass

    def progress(self, total: int, desc: str, leave: bool, formatter: logging.Formatter) -> Progress:
        return TqdmProgress(total, desc, leave if leave is not None else self._default_leave, self._formatter)


# ---------------------------
# MlflowSink
# ---------------------------

class MlflowSink(Sink):
    def batch_received(self, batch: dict[str, Any], context: str) -> None:
        pass

    def __init__(self, tracking_uri: str | None = None, experiment: str | None = None, artifact_uri:str | None= None) -> None:
        import mlflow  # noqa: PLC0415 (optional dependency)
        self.mlflow = mlflow
        if tracking_uri:
            self.mlflow.set_tracking_uri(tracking_uri)

        self.artifact_uri = artifact_uri
        self.experiment = experiment
        self._run_active = False
        self._run_id = None
        self._experiment_id = None

    def start(self, run_name: str | None,
              params: dict[str, Any] | None, tags: dict[str, Any] | None) -> None:
        exp_name = self.experiment
        if exp_name:
            exp = self.mlflow.get_experiment_by_name(exp_name)
            exp_id = exp.experiment_id if exp else self.mlflow.create_experiment(exp_name, artifact_location=self.artifact_uri)
        else:
            exp_id = None

        active = self.mlflow.active_run()
        if active is None:
            self.mlflow.start_run(
                experiment_id=exp_id,
                run_name=run_name,
                tags=tags or {},
                log_system_metrics=True,
            )
        #     self._run_id = run.info.run_id
        #     self._experiment_id = run.info.experiment_id
        # else:
        #     self._run_id = active.info.run_id
        #     self._experiment_id = active.info.experiment_id
        if params:
            try:
                self.mlflow.log_params(params)
            except Exception:  # noqa: BLE001, S110
                pass
        self._run_active = True

    # @property
    # def run_id(self):
    #     return self._run_id

    # @property
    # def experiment_id(self):
    #     return self._experiment_id

    def end(self, status: str = "FINISHED") -> None:
        if self._run_active:
            self.mlflow.end_run(status=status)
            self._run_active = False

    def event(self, level: str, message: str, context: str) -> None:
        # MLflow doesn't handle free-form log events; ignore
        pass

    def metric(self, name: str, value: float, step:int, context: str) -> None:
        # Context is ignored → metric name must be explicit
        self.mlflow.log_metric(name, float(value), step=step, synchronous=False)

    def metrics(self, values: dict[str, float], step: int, context: str) -> None:
        pass

    def hparams(self, values: dict[str, Any], context: str) -> None:
        flat_params: dict[str, str | float | int] = {}
        for key, value in values.items():
            if isinstance(value, bool):
                flat_params[key] = str(value)
            elif isinstance(value, (str, int, float)):
                flat_params[key] = value
            else:
                flat_params[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if flat_params:
            self.mlflow.log_params(flat_params)
        self.mlflow.log_text(
            json.dumps(values, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            "hparams.json",
        )

    def figure(self, name: str, figure: Any, context: str) -> None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        tmp.close()
        try:
            if hasattr(figure, "savefig"):
                figure.savefig(tmp.name, bbox_inches="tight")
            elif callable(figure):
                figure(tmp.name)
            else:
                raise TypeError("figure must be matplotlib.Figure or callable(path)")
            artifact_path = f"figures/{name}"
            self.mlflow.log_artifact(tmp.name, artifact_path=artifact_path)
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def artifact(self, path: str | Path, dest: str | None, context: str) -> None:
        if self.artifact_uri is not None:
            # Context is ignored → artifact path only depends on dest
            artifact_path = dest or ""
            if os.path.isdir(path):
                self.mlflow.log_artifacts(path, artifact_path=artifact_path)
            else:
                self.mlflow.log_artifact(path, artifact_path=artifact_path)

    def progress(self, total: int, desc: str, leave: bool, formatter: logging.Formatter) -> Progress:
        # MLflow has no progress bar concept
        return NullProgress()

class WandbSink(Sink):
    def batch_received(self, batch: dict[str, Any], context: str) -> None:
        pass

    def __init__(self, tracking_uri: str | None = None, experiment: str | None = None, artifact_uri: str | None = None) -> None:
        import wandb  # noqa: PLC0415 (optional dependency)
        self.wandb = wandb
        self.base_url = tracking_uri
        self.project = experiment
        self._run = None
        self._run_active = False

    def start(self, run_name: str | None,
              params: dict[str, Any] | None, tags: dict[str, Any] | None) -> None:
        if self.base_url:
            self.wandb.login(host=self.base_url)

        active = self.wandb.run
        if active is None:
            self._run = self.wandb.init(
                project=self.project,
                name=run_name,
                config=params or {},
                tags=list(tags.keys()) if tags else None,
            )
        else:
            self._run = active
            if params:
                self._run.config.update(params, allow_val_change=True)
        self._run_active = True


    def end(self, status: str = "FINISHED") -> None:
        if self._run_active:
            exit_code = 0 if status == "FINISHED" else 1
            self._run.finish(exit_code=exit_code)
            self._run_active = False

    def event(self, level: str, message: str, context: str) -> None:
        # W&B has no free-form event log; ignore
        pass

    def metric(self, name: str, value: float, step: int, context: str) -> None:
        # Context is ignored → metric name must be explicit
        self._run.log({name: float(value)})

    def metrics(self, values: dict[str, float], step: int, context: str) -> None:
        to_log = list(values.items())
        for k, v in to_log[:-1]:
            self._run.log({k: v}, commit=False)
        k, v = to_log[-1]
        self._run.log({k: v}, commit=True)

    def hparams(self, values: dict[str, Any], context: str) -> None:
        flat_params: dict[str, str | float | int] = {}
        for key, value in values.items():
            if isinstance(value, bool):
                flat_params[key] = str(value)
            elif isinstance(value, (str, int, float)):
                flat_params[key] = value
            else:
                flat_params[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if flat_params:
            self._run.config.update(flat_params, allow_val_change=True)
        # Full structured copy as an artifact-style text file
        self.save_text(
            json.dumps(values, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            "hparams.json",
        )

    def figure(self, name: str, figure: Any, context: str) -> None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        tmp.close()
        try:
            if hasattr(figure, "savefig"):
                figure.savefig(tmp.name, bbox_inches="tight")
                self._run.log({f"figures/{name}": self.wandb.Image(tmp.name)})
            elif callable(figure):
                figure(tmp.name)
                self._run.log({f"figures/{name}": self.wandb.Image(tmp.name)})
            else:
                raise TypeError("figure must be matplotlib.Figure or callable(path)")
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def artifact(self, path: str | Path, dest: str | None, context: str) -> None:
        # Context is ignored → artifact name only depends on dest
        name = (dest or os.path.basename(str(path).rstrip("/"))).replace("/", "_") or "artifact"
        art = self.wandb.Artifact(name, type="files")
        if os.path.isdir(path):
            art.add_dir(path)
        else:
            art.add_file(path)
        self._run.log_artifact(art)

    def progress(self, total: int, desc: str, leave: bool, formatter: logging.Formatter) -> Progress:
        # W&B has no progress bar concept
        return NullProgress()

    def save_text(self, text: str, filename: str) -> None:
        out_dir = self._run.dir
        full = os.path.join(out_dir, filename)
        with open(full, "w", encoding="utf-8") as f:
            f.write(text)
        self._run.save(full, base_path=out_dir)


class LocalArtifactSink(Sink):
    def batch_received(self, batch: dict[str, Any], context: str) -> None:
        pass

    def __init__(self, base_path: str) -> None:
        self.base_path = Path(base_path)

    def start(self, run_name: str | None, params: dict[str, Any] | None, tags: dict[str, Any] | None) -> None:
        self.base_path.mkdir(parents=True, exist_ok=True)

    def end(self, status: str = "FINISHED") -> None:
        pass

    def event(self, level: str, message: str, context: str) -> None:
        pass

    def metric(self, name: str, value: float, step: int, context: str) -> None:
        pass

    def metrics(self, values: dict[str, float], step: int, context: str) -> None:
        pass

    def hparams(self, values: dict[str, Any], context: str) -> None:
        self.base_path.mkdir(parents=True, exist_ok=True)
        path = self.base_path / "hparams.yml"
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(values, f, sort_keys=False, allow_unicode=True)

    def dest_path(self, name: str, dest: str | None) -> Path:
        if dest:
            return self.base_path / dest / name
        return self.base_path / name

    def figure(self, name: str, figure: Any, context: str) -> None:
        figure_path = self.base_path / "figures" / f"{name}.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(figure, "savefig"):
            figure.savefig(figure_path, bbox_inches="tight")
        elif callable(figure):
            figure(str(figure_path))
        else:
            raise TypeError("figure must be matplotlib.Figure or callable(path)")

    def artifact(self, path: str | Path, dest: str | None, context: str) -> None:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(path)
        target = self.dest_path(source.name, dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)

    def progress(self, total: int, desc: str, leave: bool, formatter: logging.Formatter) -> Progress:
        return NullProgress()


# ---------------------------
# UnifiedLogger
# ---------------------------

class UnifiedLogger:
    def __init__(self, formatter: logging.Formatter, level: int = logging.INFO) -> None:
        self._formatter = formatter
        self._sinks: list[Sink] = []
        self._context = LogContext()
        self._pbar: Progress = NullProgress()
        self._level = level

    def set_level(self, level: str | int) -> None:
        """Change the active logging level (e.g. 'DEBUG', 'WARNING')."""
        if isinstance(level, str):
            level = getattr(logging, level.upper(), logging.INFO)
        self._level = level

    def get_level(self) -> int:
        return self._level  # pyright: ignore[reportReturnType]

    def add_sink(self, sink: Sink) -> None: self._sinks.append(sink)

    def remove_sink(self, sink: Sink) -> None:
        self._sinks.remove(sink)

    def remove_sinks_by_type(self, sink_type: type) -> None:
        self._sinks = [sink for sink in self._sinks if not isinstance(sink, sink_type)]

    def set_log_file(self, path: str) -> None:
        for sink in self._sinks:
            if isinstance(sink, StdLogSink):
                sink.set_path(path)
                return
        raise RuntimeError("UnifiedLogger has no StdLogSink configured.")

    def get_log_file(self) -> str | None:
        for sink in self._sinks:
            if isinstance(sink, StdLogSink):
                return sink.get_path()
        return None

    # ---- Context management ----
    def context(self, label: str) -> None: self._context.push(label)
    def uncontext(self) -> None: self._context.pop()
    def context_label(self) -> str: return self._context.as_str()

    # ---- Run lifecycle ----
    def start_run(self, run_name: str | None = None,
                  params: dict[str, Any] | None = None, tags: dict[str, Any] | None = None) -> None:
        started = []
        try:
            for sink in self._sinks:
                started.append(sink)
                sink.start(run_name, params, tags)
        except BaseException:
            for sink in reversed(started):
                try:
                    sink.end("FAILED")
                except Exception:  # noqa: BLE001, S110
                    pass
            raise
        if run_name:
            self.context(run_name)

    def end_run(self, status: str = "FINISHED") -> None:
        errors = []
        try:
            try:
                self.progress_close()
            except Exception as error:  # noqa: BLE001
                errors.append(error)
            for sink in self._sinks:
                try:
                    sink.end(status)
                except Exception as error:  # noqa: BLE001
                    errors.append(error)
        finally:
            self.uncontext()
        if errors:
            raise errors[0]

    def batch_received(self, batch: Any) -> None:
        """Notify sinks that a valid batch has reached the trainer, before processing.

        The logger supplies its current context. It does not inspect or modify
        the batch, time retrieval, or synchronize CUDA. Sinks must treat the
        batch as read-only and should not retain it. Notification errors
        propagate to the caller.
        """
        context = self.context_label()
        for sink in self._sinks:
            sink.batch_received(batch, context=context)

    # ---- Events ----
    def log_event(self, level: str, msg: str) -> None:
        lvl = getattr(logging, level.upper(), logging.INFO)
        if lvl < self._level:
            return  # below threshold → skip

        prefix = self.context_label()
        full_msg = f"{prefix} | {msg}" if prefix else msg
        ctx = self.context_label()
        for s in self._sinks:
            try:
                s.event(level, full_msg, context=ctx)
            except Exception:  # noqa: BLE001, S110
                pass
    def info(self, msg: str) -> None: self.log_event("INFO", msg)
    def warning(self, msg: str) -> None: self.log_event("WARNING", msg)
    def error(self, msg: str) -> None: self.log_event("ERROR", msg)
    def debug(self, msg: str) -> None: self.log_event("DEBUG", msg)

    # ---- Metrics ----
    def metric(self, name: str, value: float, step:int = 0) -> None:
        ctx = self.context_label()
        for s in self._sinks:
            try: s.metric(name, float(value), step=step, context=ctx)
            except Exception: pass  # noqa: BLE001, S110

    def metrics(self, values: dict, step: int, context: str) -> None:
        ctx = self.context_label()
        for s in self._sinks:
            try: s.metrics(values, step=step, context=ctx)
            except Exception: pass  # noqa: BLE001, S110

    def hparams(self, values: dict[str, Any]) -> None:
        ctx = self.context_label()
        for s in self._sinks:
            try: s.hparams(values, context=ctx)
            except Exception: pass  # noqa: BLE001, S110

    # ---- Figures / Artifacts ----
    def figure(self, name: str, figure: Any) -> None:
        ctx = self.context_label()
        for s in self._sinks:
            try: s.figure(name, figure, context=ctx)
            except Exception: pass  # noqa: BLE001, S110

    def artifact(self, path: str | Path, dest: str | None = None) -> None:
        ctx = self.context_label()
        for s in self._sinks:
            try: s.artifact(path, dest, context=ctx)
            except Exception: pass  # noqa: BLE001, S110

    # ---- Progress ----
    def progress_start(self, total: int, *, desc: str | None = None, leave: bool = True) -> Progress:
        # skip entirely if below level
        if logging.INFO < self._level:
            self._pbar = NullProgress()
            return self._pbar

        try:
            self._pbar.close()
        except Exception:  # noqa: BLE001, S110
            pass

        prefix = self.context_label()
        combined = f"{prefix} | {desc}" if desc and prefix else (desc or prefix)
        frame = inspect.currentframe().f_back
        filename = os.path.basename(frame.f_code.co_filename)
        lineno = frame.f_lineno
        record = logging.LogRecord(
            name="UnifiedLogger.progress",
            level=logging.INFO,
            pathname=filename,
            lineno=lineno,
            msg=combined,
            args=(),
            exc_info=None,
        )
        formatted = self._formatter.format(record)

        for s in self._sinks:
            try:
                self._pbar = s.progress(total, formatted, leave, self._formatter)
                if not isinstance(self._pbar, NullProgress):
                    return self._pbar
            except Exception: continue  # noqa: BLE001, S112
        self._pbar = NullProgress()
        return self._pbar

    def progress_status(self, msg: str, level: str = "INFO") -> None:
        lvl = getattr(logging, level.upper(), logging.INFO)
        if lvl < self._level:
            return

        desc = self.context_label()
        full_msg = f"{desc} | {msg}" if desc else msg
        self._pbar.status(full_msg, level)

    def progress_advance(self, n: int = 1) -> None:
        self._pbar.advance(n)

    def progress_close(self) -> None: self._pbar.close()

@contextmanager
def suppress_stdout_logging(logger: UnifiedLogger) -> Iterator[None]:
    for sink in logger._sinks:
        if isinstance(sink, StdLogSink):
            for handler in sink._logger.handlers:
                levels = getattr(handler, "_suppressed_levels", None)
                if levels is None:
                    levels = []
                    handler._suppressed_levels = levels  # pyright: ignore[reportAttributeAccessIssue]
                levels.append(handler.level)
                handler.setLevel(logging.CRITICAL + 1)
    try:
        yield
    finally:
        for sink in logger._sinks:
            if isinstance(sink, StdLogSink):
                for handler in sink._logger.handlers:
                    levels = getattr(handler, "_suppressed_levels", None)
                    if not levels:
                        continue
                    handler.setLevel(levels.pop())
                    if len(levels) == 0:
                        del handler._suppressed_levels  # pyright: ignore[reportAttributeAccessIssue]

# ---------------------------
# Singleton
# ---------------------------

_singleton: UnifiedLogger | None = None
def get_logger(level: str | int = logging.INFO) -> UnifiedLogger:
    global _singleton
    if _singleton is None:
        FMT_INFO  = "%(asctime)s | %(levelname)s | %(message)s"
        FMT_OTHER = "%(asctime)s | %(levelname)s | %(filename)s:%(lineno)3d | %(message)s"
        formatter = LevelAwareFormatter(FMT_INFO, FMT_OTHER)

        _singleton = UnifiedLogger(formatter=formatter, level=level)  # pyright: ignore[reportArgumentType]
        _singleton.add_sink(StdLogSink(path="sleepwalker.log", formatter=formatter))
        _singleton.add_sink(TqdmSink(formatter=formatter))
    else:
        _singleton.set_level(level)
    return _singleton

logger: UnifiedLogger = get_logger()
