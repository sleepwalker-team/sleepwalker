"""Shared trainer lifecycle for Sleepwalker experiments.

This module provides the common mechanics used by concrete trainers: optional
preprocessor warmup, checkpoint creation, and the fit/test loop that higher-level scripts call through
``sleepwalker.trainer.Run``.

Concrete task logic lives in subclasses such as
``MulticlassTrainer`` and ``MultiLabelTrainer``.
"""

import inspect
import os
import random
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import CyclicLR, OneCycleLR
from torch.utils.data import DataLoader

from sleepwalker.models.BaseModel import BaseModel
from sleepwalker.trainer.utils.disk import CloudpickleAdapter, load_checkpoint
from sleepwalker.training.loader import build_warmup_loader
from sleepwalker.utils import logger


def capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].copy()),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }

def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state["bit_generator"], numpy_state["state"].cpu().numpy(), numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available():
            raise RuntimeError("The checkpoint contains CUDA RNG state, but CUDA is not available.")
        if len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError(f"The checkpoint contains RNG state for {len(state['cuda'])} CUDA devices, but {torch.cuda.device_count()} are available.")
        torch.cuda.set_rng_state_all(state["cuda"])


def build_lr_scheduler(lr_scheduler_fn: Callable[..., torch.optim.lr_scheduler.LRScheduler] | None, optimizer: torch.optim.Optimizer, epochs: int, steps_per_epoch: int) -> tuple[torch.optim.lr_scheduler.LRScheduler | None, bool]:
    """Build a scheduler once and supply missing training-length arguments."""
    if lr_scheduler_fn is None:
        return None, False
    if steps_per_epoch < 1:
        raise ValueError("Cannot build a learning-rate scheduler for an empty training loader.")

    parameters = inspect.signature(lr_scheduler_fn).parameters
    arguments = {}
    total_steps = parameters.get("total_steps")
    if total_steps is not None and total_steps.default in (None, inspect.Parameter.empty):
        scheduler_epochs = parameters.get("epochs")
        scheduler_steps = parameters.get("steps_per_epoch")
        if scheduler_epochs is not None and scheduler_steps is not None:
            if scheduler_epochs.default in (None, inspect.Parameter.empty):
                arguments["epochs"] = epochs
            if scheduler_steps.default in (None, inspect.Parameter.empty):
                arguments["steps_per_epoch"] = steps_per_epoch
        else:
            arguments["total_steps"] = epochs * steps_per_epoch

    scheduler = lr_scheduler_fn(optimizer, **arguments)
    return scheduler, isinstance(scheduler, (OneCycleLR, CyclicLR))


class BaseTrainer(ABC):
    """Abstract base class for model training and inference helpers.

    Subclasses implement task-specific epoch execution. This base class handles
    preprocessor warmup, checkpointing, and the train/test lifecycle.
    """

    def __init__(
        self,
        *,
        epochs: int,
        optimizer: Callable[[torch.nn.Module], torch.optim.Optimizer],
        device: str = "cuda:0",
        warmup_device: str = "cpu",
        save_every: int = 10,
        eval_every: int = 10,
        lr_scheduler: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler] | None = None,
        early_stopping: int | None = None,
        return_best: bool = True,
        train_transform: list[Callable] | None = None,
    ) -> None:
        if not isinstance(return_best, bool):
            raise TypeError("return_best must be a bool.")
        self.epochs = epochs
        self.optimizer_fn = optimizer
        self.lr_scheduler_fn = lr_scheduler
        self.device = device
        self.warmup_device = warmup_device
        self.save_every = save_every
        self.eval_every = eval_every
        self.early_stopping_patience = early_stopping
        self.return_best = return_best
        self.train_transform = train_transform
        self.optimizer = None
        self.lr_scheduler = None
        self.scheduler_per_batch = None
        self.completed_epochs = 0
        self.steps_per_epoch = None
        self.losses = []
        self.outputs = []
        self.val_losses = []
        self.best_model_idx = None
        self.best_model_state = None
        self.steps = {"train": 0, "val": 0, "test": 0}
        self.epoch_step = 0
        self.rng_state = None

    def validate_training_state(self, model: torch.nn.Module) -> None:
        """Fail if the serialized model, optimizer, and scheduler graph is inconsistent."""
        if not isinstance(model, torch.nn.Module):
            raise TypeError(f"Expected a torch.nn.Module, got {type(model).__name__}.")
        if self.optimizer is None:
            if self.lr_scheduler is not None or self.scheduler_per_batch is not None or self.completed_epochs != 0 or self.steps_per_epoch is not None:
                raise RuntimeError("Trainer has partial training state without an optimizer.")
            return
        if self.steps_per_epoch is None or self.scheduler_per_batch is None:
            raise RuntimeError("Trainer has incomplete optimizer or scheduler state.")
        if self.lr_scheduler_fn is not None and self.lr_scheduler is None:
            raise RuntimeError("Trainer is configured with a scheduler but has no scheduler state.")
        if self.lr_scheduler_fn is None and self.lr_scheduler is not None:
            raise RuntimeError("Trainer has scheduler state but is not configured with a scheduler.")
        model_parameters = {id(parameter) for parameter in model.parameters()}
        optimizer_parameters = [parameter for group in self.optimizer.param_groups for parameter in group["params"]]
        if any(id(parameter) not in model_parameters for parameter in optimizer_parameters):
            raise RuntimeError("Optimizer parameters do not belong to the supplied model.")
        if self.lr_scheduler is not None and self.lr_scheduler.optimizer is not self.optimizer:
            raise RuntimeError("Scheduler is not attached to trainer.optimizer.")
        if self.completed_epochs < 0 or self.completed_epochs > self.epochs:
            raise RuntimeError(f"Trainer completed_epochs={self.completed_epochs} is invalid for epochs={self.epochs}.")

    def save_checkpoint(self, path: str | os.PathLike, model: torch.nn.Module, *, metadata: dict[str, Any] | None = None) -> Path:
        """Serialize training state and caller-owned metadata in one payload.

        Metadata is passed by the runner; it is not retained as trainer state.
        """
        self.validate_training_state(model)
        if self.optimizer is None:
            raise RuntimeError("Cannot save a checkpoint before training has been initialized.")
        self.rng_state = capture_rng_state()
        checkpoint_path = Path(path)
        torch.save({"trainer": self, "model": model, "metadata": metadata or {}}, checkpoint_path, pickle_module=CloudpickleAdapter)
        return checkpoint_path

    @classmethod
    def load_checkpoint(cls, path: str | os.PathLike, map_location: str | torch.device | None = None) -> tuple["BaseTrainer", torch.nn.Module]:
        """Return the validated trainer/model pair. disk.load_checkpoint also exposes metadata."""
        checkpoint = load_checkpoint(path, map_location)
        trainer, model = checkpoint["trainer"], checkpoint["model"]
        if not isinstance(trainer, cls):
            raise TypeError(f"Expected a {cls.__name__} checkpoint, got {type(trainer).__name__}.")
        return trainer, model

    def apply_train_transform(self, x: torch.Tensor) -> torch.Tensor:
        """Apply per-sample augmentation transforms to a batch tensor.

        Args:
            x: Input tensor shaped ``[B, T, C]``.

        Returns:
            A tensor with the same shape and dtype after sequentially applying
            the configured ``train_transform`` callables.
        """
        if self.train_transform is None or len(self.train_transform) == 0:
            return x

        x_device = x.device
        out = []
        for sample in x:
            sample_df = pd.DataFrame(sample.detach().cpu().numpy())
            for transform in self.train_transform:
                sample_df = transform(sample_df)
            out.append(torch.from_numpy(sample_df.to_numpy()).to(x_device, dtype=x.dtype))
        return torch.stack(out, dim=0)

    def warmup_preprocessor(self, model: torch.nn.Module, data_loader: DataLoader, device: str = "cuda") -> torch.nn.Module:
        """Warm up model preprocessing steps that need streaming statistics.

        Args:
            model: Model instance exposing the ``BaseModel`` preprocessor API.
            data_loader: Loader that yields batches with a ``data`` field.
            device: Device used while warming preprocessors.

        Returns:
            The warmed model. The object is mutated in place.
        """
        custom_warmup = getattr(model, "warmup_preprocessor", None)
        if custom_warmup is not None:
            return custom_warmup(data_loader, device)
        if not isinstance(model, BaseModel):
            raise TypeError(f"{type(model).__name__} must be a BaseModel or define warmup_preprocessor().")

        model.to(device)
        total_batches = len(data_loader)
        steps: list[Any] = list(model.preprocessors)
        for idx, step in enumerate(steps):
            logger.progress_start(total_batches, desc=f" {idx}/{len(steps) - 1}", leave=True)
            if hasattr(step, "requires_warmup") and step.requires_warmup():
                for batch in data_loader:
                    if batch is None:
                        continue
                    x = batch["data"].to(device)
                    x = model.apply_preprocessors(x, idx)
                    step.update(x)
                    logger.progress_advance(1)
            else:
                logger.progress_advance(total_batches)
            logger.progress_close()

        return model

    def warmup_trainer(self, data_loader: DataLoader, device: str = "cuda") -> None:
        """Run trainer-specific warmup before optimization starts.

        Notes:
            The base implementation is a no-op. Subclasses use this hook for
            class-count estimation, loss reweighting, and related setup.
        """
        return

    def set_loader_epoch(self, loader: Any, epoch: int) -> None:
        sampler = loader.sampler
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

    def test(self, model: torch.nn.Module, test_loader: DataLoader) -> tuple[float, Any]:
        """Run evaluation on one prepared loader."""
        model.eval()
        logger.context("TEST")
        try:
            with torch.inference_mode():
                return self.run_epoch(test_loader, None, model, "TEST")
        finally:
            logger.uncontext()

    def fit(self, model: torch.nn.Module, train_loader: DataLoader, val_loader: DataLoader | None = None, *, checkpoint_metadata: dict[str, Any] | None = None) -> dict[str, Any]:  # noqa: C901
        """Initialize or continue this trainer's model and optimization state."""
        if len(train_loader) < 1:
            raise ValueError("Cannot train with an empty training loader.")

        self.validate_training_state(model)
        initializing = self.optimizer is None
        self.set_loader_epoch(train_loader, self.completed_epochs)
        warmup_loader: Any = build_warmup_loader(train_loader)
        logger.context("Warmup trainer")
        try:
            # On resume, owners reuse saved statistics and rebind callbacks to
            # the reconstructed dataset before any training worker starts.
            self.warmup_trainer(warmup_loader)
        finally:
            logger.uncontext()
        if initializing:
            logger.context("Warmup preprocessors")
            try:
                self.warmup_preprocessor(model, warmup_loader, self.warmup_device)
            finally:
                logger.uncontext()

            model.to(self.device)
            self.optimizer = self.optimizer_fn(model)
            self.steps_per_epoch = len(train_loader)
            self.lr_scheduler, self.scheduler_per_batch = build_lr_scheduler(self.lr_scheduler_fn, self.optimizer, self.epochs, self.steps_per_epoch)
            self.validate_training_state(model)
        else:
            if len(train_loader) != self.steps_per_epoch:
                raise ValueError(f"The checkpoint used {self.steps_per_epoch} training steps per epoch, but the new loader has {len(train_loader)}.")
            if self.completed_epochs >= self.epochs:
                raise RuntimeError(f"Training is already complete after {self.completed_epochs} epochs.")
            model.to(self.device)
            if self.rng_state is not None:
                restore_rng_state(self.rng_state)
            logger.info(f"Continuing training after {self.completed_epochs} completed epochs.")

        if self.early_stopping_patience and val_loader is None:
            logger.warning("early_stopping was set to true, but no validation dataset was given. Disabling early stopping")
            self.early_stopping_patience = None

        stopped_early = False
        for epoch in range(self.completed_epochs, self.epochs):
            self.set_loader_epoch(train_loader, epoch)
            model.train()
            logger.context(f"TRAIN [{epoch+1}/{self.epochs}]")
            try:
                loss, output = self.run_epoch(train_loader, self.optimizer, model, f"TRAIN [{epoch+1}/{self.epochs}]", self.lr_scheduler if self.scheduler_per_batch else None)
            finally:
                logger.uncontext()
            self.outputs.append({"train": output})
            self.losses.append({"train": loss})

            epoch_number = epoch + 1
            if self.lr_scheduler is not None and not self.scheduler_per_batch:
                self.lr_scheduler.step()

            if val_loader is not None and self.eval_every > 0 and epoch_number % self.eval_every == 0:
                model.eval()
                logger.context(f"VAL [{epoch+1}/{self.epochs}]")
                try:
                    with torch.inference_mode():
                        val_loss, val_output = self.run_epoch(val_loader, None, model, f"VAL [{epoch+1}/{self.epochs}]")
                finally:
                    logger.uncontext()
                self.outputs[-1]["val"] = val_output
                self.losses[-1]["val"] = val_loss
                self.val_losses.append(val_loss)

                best_validation_idx = int(np.argmin(self.val_losses))
                if self.best_model_idx is None or best_validation_idx == len(self.val_losses) - 1:
                    self.best_model_idx = epoch
                    if self.return_best:
                        self.best_model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

                if self.early_stopping_patience and epoch - self.best_model_idx >= self.early_stopping_patience:
                    logger.info(f"Early stopping after {epoch} epochs - best epoch was {self.best_model_idx}")
                    stopped_early = True

            self.epoch_step += 1
            self.completed_epochs = epoch_number

            if self.save_every > 0 and epoch_number % self.save_every == 0:
                logger.info(f"Logging training checkpoint after {epoch_number} epochs.")
                with tempfile.TemporaryDirectory(prefix="sleepwalker_training_checkpoint_") as temporary_directory:
                    checkpoint_path = self.save_checkpoint(Path(temporary_directory) / "checkpoint.pt", model, metadata=checkpoint_metadata)
                    logger.artifact(path=checkpoint_path, dest=str(epoch_number))

            if stopped_early:
                break

        result: dict[str, Any] = {"losses": self.losses, "outputs": self.outputs}
        if self.return_best and self.best_model_state is not None:
            result["best_model"] = self.best_model_idx
            result["best_model_state"] = self.best_model_state
        return result

    @abstractmethod
    def run_epoch(self, loader: DataLoader, opt: torch.optim.Optimizer | None, model: torch.nn.Module, prefix: str = "", lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None) -> tuple[float, Any]:
        raise NotImplementedError
