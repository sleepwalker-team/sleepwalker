"""Concrete trainer for multi-task, multi-resolution classification.

The repository uses this trainer for experiments where one input window
produces several task-specific categorical predictions, potentially at
different temporal resolutions.
"""

import copy
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import torch
from jaxtyping import Int
from torch.utils.data import DataLoader

from sleepwalker.deployment.contract import validate_output_contract
from sleepwalker.metrics import (
    accuracy_from_confusion_matrix,
    cohen_kappa_from_confusion_matrix,
    f1_score_from_confusion_matrix,
)
from sleepwalker.trainer.BaseTrainer import BaseTrainer
from sleepwalker.trainer.losses import (
    build_multilabel_task_masks,
    class_weights_for_loss,
    estimate_multilabel_class_cnts,
)
from sleepwalker.trainer.utils.display import (
    format_confusion_table,
    render_confusion_table_grid,
)
from sleepwalker.utils import logger


class MultiLabelTrainer(BaseTrainer):
    """
    Train a classifier with one categorical head per configured task.

    Each task contributes its own label set and target resolution. Smaller
    target resolutions are expanded into multiple steps inside the largest
    dataset target window.

    Args:
        epochs: Number of training epochs.
        optimizer: Factory that builds an optimizer for the model.
        output_contract: Shared ordered task outputs and annotation policy.
        task_losses: Per-task loss_function, loss_mode, class_counts,
            class_weights, and task_weight; contains no output geometry.
        condition_task: Optional task whose labels gate the loss for other
            tasks.
        condition_labels: Labels within ``condition_task`` that activate the
            conditioned tasks.
        conditioned_tasks: Tasks whose losses should be masked by
            ``condition_task``.
        device: Torch device used for training and inference.
        warmup_device: Device used during preprocessor warmup.
        save_every: Checkpoint cadence in epochs.
        eval_every: Validation cadence in epochs.
        lr_scheduler: Optional scheduler factory.
        early_stopping: Optional validation patience.
        return_best: Whether to return the lowest-loss validation checkpoint
            instead of leaving the model at its last training epoch.
        log_batches: Whether to emit batch-level metric logs.
        balance_batches: Use training class counts to configure frequency-based
            acceptance in the target callback. Counts are shared with loss
            weighting and retained for resume; minibatch quotas are approximate.

    """

    def __init__(
        self,
        epochs: int,
        optimizer: Callable[[torch.nn.Module], torch.optim.Optimizer],
        output_contract: dict[str, Any],
        task_losses: dict[str, dict[str, Any]],
        condition_task: str | None = None,
        condition_labels: list[str] | None = None,
        conditioned_tasks: list[str] | None = None,
        device: str = "cuda:0",
        warmup_device: str = "cpu",
        save_every: int = 10,
        eval_every: int = 10,
        lr_scheduler: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler] | None = None,
        early_stopping: int | None = None,
        return_best: bool = True,
        log_batches: bool = True,
        balance_batches: bool = False,
    ) -> None:
        super().__init__(
            epochs=epochs,
            optimizer=optimizer,
            device=device,
            warmup_device=warmup_device,
            save_every=save_every,
            eval_every=eval_every,
            lr_scheduler=lr_scheduler,
            early_stopping=early_stopping,
            return_best=return_best,
        )
        self.log_batches = log_batches

        validate_output_contract(output_contract)
        if output_contract["type"] != "multitask" or set(task_losses) != set(output_contract["tasks"]):
            raise ValueError("MultiLabelTrainer requires a multitask contract and matching task_losses.")
        self.output_contract = copy.deepcopy(output_contract)
        self.task_config = self.output_contract["tasks"]
        self.task_losses = copy.deepcopy(task_losses)
        for task, options in self.task_losses.items():
            if set(options) - {"loss_function", "loss_mode", "class_counts", "class_weights", "task_weight"}:
                raise ValueError(f"Task '{task}' loss settings contain non-loss fields.")
            counts = options.get("class_counts")
            if counts is not None and (set(counts) != set(self.task_config[task]["classes"]) or any(count <= 0 for count in counts.values())):
                raise ValueError(f"Task '{task}' class_counts must contain positive counts for exactly its classes.")
        self.estimated_class_counts = {}
        self.balance_batches = bool(balance_batches)

        if condition_task is None:
            if condition_labels is not None or conditioned_tasks is not None:
                raise ValueError("condition_labels and conditioned_tasks require condition_task to be set.")
            self.condition_task = None
            self.condition_label_idx = set()
            self.conditioned_tasks = set()
        else:
            if condition_task not in self.task_config:
                raise ValueError(f"Unknown condition_task '{condition_task}'.")
            if condition_labels is None or len(condition_labels) == 0:
                raise ValueError("condition_labels must not be empty when condition_task is set.")

            condition_cfg = self.task_config[condition_task]
            unknown_labels = [label for label in condition_labels if label not in condition_cfg["classes"]]
            if len(unknown_labels) > 0:
                raise ValueError(
                    f"condition_labels contains labels not present in task '{condition_task}': {unknown_labels}"
                )

            if conditioned_tasks is None:
                conditioned_tasks = [task for task in self.task_config if task != condition_task]
            unknown_tasks = [task for task in conditioned_tasks if task not in self.task_config]
            if len(unknown_tasks) > 0:
                raise ValueError(f"conditioned_tasks contains unknown tasks: {unknown_tasks}")
            if condition_task in conditioned_tasks:
                raise ValueError("condition_task must not also be listed in conditioned_tasks.")

            self.condition_task = condition_task
            self.condition_label_idx = {condition_cfg["classes"].index(label) for label in condition_labels}
            self.conditioned_tasks = set(conditioned_tasks)

        self.task_loss_functions = {}
        self.task_loss_weights = {}
        for task in self.task_config:
            if self.task_losses[task].get("loss_function") is None:
                raise ValueError(f"Task '{task}' is missing loss_function.")
            self.task_loss_functions[task] = self.task_losses[task]["loss_function"]
            self.task_loss_weights[task] = float(self.task_losses[task].get("task_weight", 1))

    def warmup_trainer(self, data_loader: DataLoader, device: str = "cuda") -> None:
        """Reuse/estimate training counts, configure losses and bind balancing."""
        tasks_needing_counts = [
            task
            for task, cfg in self.task_losses.items()
            if self.balance_batches or (self.task_losses[task].get("loss_mode", "none") or "none") != "none"
        ]
        class_cnts = {
            task: dict(self.task_losses[task].get("class_counts"))  # pyright: ignore[reportArgumentType, reportCallIssue]
            for task in tasks_needing_counts
            if self.task_losses[task].get("class_counts") is not None
        }
        class_cnts.update({task: counts for task, counts in self.estimated_class_counts.items() if task in tasks_needing_counts and task not in class_cnts})
        missing_tasks = [task for task in tasks_needing_counts if task not in class_cnts]
        if missing_tasks:
            estimated = estimate_multilabel_class_cnts(
                data_loader,
                self.task_config,
                condition_task=self.condition_task,
                condition_labels=[
                    self.task_config[self.condition_task]["classes"][idx]
                    for idx in sorted(self.condition_label_idx)
                ] if self.condition_task is not None else None,
                conditioned_tasks=list(self.conditioned_tasks) if self.condition_task is not None else None,
            )
            self.estimated_class_counts.update({task: estimated[task] for task in missing_tasks})
            class_cnts.update(self.estimated_class_counts)
            logger.info(f"Estimated class counts for {missing_tasks}: {class_cnts}")
        else:
            logger.info(f"Using configured class counts: {class_cnts}")

        if self.balance_batches:
            if any(count <= 0 for counts in class_cnts.values() for count in counts.values()):
                raise ValueError("Balancing requires observed training examples from every class.")
            pending: list[Any] = [data_loader.dataset]
            while pending:
                dataset = pending.pop()
                if hasattr(dataset, "base"):
                    pending.append(dataset.base)
                elif hasattr(dataset, "datasets"):
                    pending.extend(dataset.datasets)
                else:
                    if dataset.prepare_target_callback is None:
                        raise ValueError("balance_batches requires a prepare_target callback.")
                    dataset.prepare_target_callback = partial(dataset.prepare_target_callback, class_cnts=class_cnts)

        for task, cfg in self.task_config.items():
            loss_function = self.task_losses[task].get("loss_function") or torch.nn.functional.cross_entropy
            loss_mode = self.task_losses[task].get("loss_mode", "none") or "none"
            class_weights = dict(self.task_losses[task].get("class_weights", {}))
            if loss_mode not in {"none", "inverse", "inverse-log"}:
                raise ValueError(f"Task '{task}' has invalid loss_mode '{loss_mode}'.")
            if loss_mode != "none":
                task_cnts = class_cnts.get(task)
                if task_cnts is None:
                    raise ValueError(f"Missing class counts for task '{task}'.")
                task_cnts = {label: max(float(task_cnts.get(label, 0.0)), 1.0) for label in cfg["classes"]}
                class_weights = class_weights_for_loss(class_weights, task_cnts, loss_mode)

            if len(class_weights) > 0:
                weights_torch = torch.tensor(
                    [class_weights.get(label, 1.0) for label in cfg["classes"]],
                    device=self.device,
                    dtype=torch.float32,
                )
                self.task_loss_functions[task] = partial(loss_function, weight=weights_torch)
            else:
                self.task_loss_functions[task] = loss_function

    def log_from_cms(self, cms: dict[str, np.ndarray], loss_value: float, mode: str, scope: str = "batch", step: int = 0) -> None:
        metrics = []
        for cm in cms.values():
            total = cm.sum()
            if total == 0:
                continue

            metrics.append({
                "accuracy": accuracy_from_confusion_matrix(cm),
                "f1_micro": f1_score_from_confusion_matrix(cm, macro=False),
                "f1_macro": f1_score_from_confusion_matrix(cm, macro=True),
                "kappa": cohen_kappa_from_confusion_matrix(cm),
            })

        if len(metrics) == 0:
            return

        logger.metric(f"{scope}/{mode}/accuracy", np.mean([m["accuracy"] for m in metrics]), step=step)
        logger.metric(f"{scope}/{mode}/f1_micro", np.mean([m["f1_micro"] for m in metrics]), step=step)
        logger.metric(f"{scope}/{mode}/f1_macro", np.mean([m["f1_macro"] for m in metrics]), step=step)
        logger.metric(f"{scope}/{mode}/coehns_kappa", np.mean([m["kappa"] for m in metrics]), step=step)
        logger.metric(f"{scope}/{mode}/loss", float(loss_value), step=step)

    # TODO REFACTOR
    def format_confusion_table(self, task: str, cm: np.ndarray) -> list[str]:
        return format_confusion_table(list(self.task_config[task]["classes"]), cm, title=task)

    def log_confusion_tables(self, mode: str, cm_sum: dict[str, np.ndarray]) -> None:
        blocks = [self.format_confusion_table(task, cm) for task, cm in cm_sum.items()]
        if len(blocks) > 0:
            logger.info(render_confusion_table_grid(blocks, header=f"{mode.upper()} confusion matrices"))

    def run_epoch(self, loader: DataLoader, opt: torch.optim.Optimizer | None, model: torch.nn.Module, prefix: str = "", lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None) -> tuple[float, dict[str, Int[np.ndarray, "_ _"]]]:  # noqa: C901
        """Run one train, validation, or test epoch for a multitask model.

        Args:
            loader: Dataloader producing ``data``, probability targets, and
                per-task step masks.
            opt: Optimizer for training epochs, or ``None`` during evaluation.
            model: Expected to expose ``task_config`` and return task logits.
            prefix: Progress-label prefix used to infer the logging mode.

        Returns:
            A tuple ``(epoch_loss, task_confusion_matrices)`` where the second
            element is a mapping from task name to NumPy confusion matrix.

        Raises:
            ValueError: If the model type, dataset resolution, logits, or
                targets do not match the configured task layout.
        """
        logger.progress_start(total=len(loader) * loader.batch_size, desc=prefix, leave=True)

        if not hasattr(self, "steps"):
            self.steps = {"train": 0, "val": 0, "test": 0}
        if not hasattr(self, "epoch_step"):
            self.epoch_step = 0

        loss_sum = 0.0
        loss_weight_sum = 0
        epoch_cms = {
            task: torch.zeros((len(cfg["classes"]), len(cfg["classes"])), dtype=torch.int64, device=self.device)
            for task, cfg in self.task_config.items()
        }
        mode = "train" if "TRAIN" in prefix else "val" if "VAL" in prefix else "test"
        per_task_losses = [0.0 for _ in range(len(self.task_config))]
        per_task_loss_weights = [0 for _ in range(len(self.task_config))]
        per_task_correct = [0 for _ in range(len(self.task_config))]
        per_task_counts = [0 for _ in range(len(self.task_config))]
        for batch in loader:
            if batch is None:
                continue
            logger.batch_received(batch)
            if opt is not None:
                opt.zero_grad(set_to_none=True)

            x = {key: value.to(self.device, non_blocking=True) for key, value in batch["data"].items()} if isinstance(batch["data"], dict) else batch["data"].to(self.device, non_blocking=True)
            logits = model(x)
            y = batch["target"].to(self.device, non_blocking=True)
            if "target_mask" not in batch:
                raise ValueError("Multitask batches must contain target_mask.")
            target_mask = batch["target_mask"].to(self.device, dtype=torch.bool, non_blocking=True)

            task_masks = build_multilabel_task_masks(
                y,
                target_mask,
                self.task_config,
                condition_task=self.condition_task,
                condition_labels=[
                    self.task_config[self.condition_task]["classes"][idx]
                    for idx in sorted(self.condition_label_idx)
                ] if self.condition_task is not None else None,
                conditioned_tasks=list(self.conditioned_tasks) if self.condition_task is not None else None,
            )
            losses = []
            batch_cms = {} if self.log_batches else None
            for task_idx, (task, cfg) in enumerate(self.task_config.items()):
                n_classes = len(cfg["classes"])
                n_steps = cfg["sequence_len"]
                y_task = y[:, task_idx, :n_steps, :n_classes]
                logits_task = logits[task]
                step_mask = task_masks[task]

                expected_shape = (y.shape[0], n_steps, n_classes)
                if tuple(logits_task.shape) != expected_shape:
                    raise ValueError(
                        f"Task '{task}' logits shape {tuple(logits_task.shape)} does not match expected {expected_shape}."
                    )
                if tuple(y_task.shape) != expected_shape:
                    raise ValueError(f"Task '{task}' target shape {tuple(y_task.shape)} does not match expected {expected_shape}.")
                if tuple(step_mask.shape) != expected_shape[:2]:
                    raise ValueError(f"Task '{task}' mask shape {tuple(step_mask.shape)} does not match expected {expected_shape[:2]}.")
                if not step_mask.any():
                    continue

                logits_selected = logits_task[step_mask]
                y_selected = y_task[step_mask]
                if not torch.allclose(y_selected.sum(dim=-1), torch.ones(y_selected.shape[0], device=y_selected.device), atol=1e-5):
                    raise ValueError(f"Task '{task}' valid targets must sum to one.")

                loss_task = self.task_loss_functions[task](logits_selected, y_selected)
                loss_task = self.task_loss_weights[task] * loss_task
                pred_selected = logits_selected.argmax(dim=-1)
                pred_flat = pred_selected.reshape(-1)
                y_flat = y_selected.argmax(dim=-1).reshape(-1)

                task_loss_weight = int(y_flat.numel())
                per_task_losses[task_idx] += float(loss_task.item()) * task_loss_weight
                per_task_loss_weights[task_idx] += task_loss_weight
                per_task_correct[task_idx] += int((pred_flat == y_flat).sum().item())
                per_task_counts[task_idx] += int(y_flat.numel())
                if opt is None or loss_task.requires_grad:
                    losses.append(loss_task)

                counts = torch.bincount(
                    y_flat.to(dtype=torch.int64) * n_classes + pred_flat.to(dtype=torch.int64),
                    minlength=n_classes * n_classes,
                ).reshape(n_classes, n_classes)
                epoch_cms[task] += counts
                if self.log_batches and batch_cms is not None:
                    batch_cms[task] = counts.detach().cpu().numpy()

            if len(losses) == 0:
                continue
            loss = torch.stack(losses).mean()

            if opt is not None:
                loss.backward()
                opt.step()

            batch_loss_weight = int(y.shape[0])
            loss_sum += float(loss.item()) * batch_loss_weight
            loss_weight_sum += batch_loss_weight

            if self.log_batches and batch_cms:
                self.log_from_cms(batch_cms, float(loss.item()), mode=mode, scope="batch", step=self.steps[mode])

            task_desc_parts = []
            for task_idx, task in enumerate(self.task_config):
                if per_task_loss_weights[task_idx] == 0 or per_task_counts[task_idx] == 0:
                    task_desc_parts.append(f"{task[:5]}: n/a")
                    continue
                task_loss = per_task_losses[task_idx] / per_task_loss_weights[task_idx]
                task_acc = per_task_correct[task_idx] / per_task_counts[task_idx] * 100.0
                task_desc_parts.append(f"{task[:5]}: {task_loss:2.4f} - {task_acc:2.2f}")
            task_desc = " ".join(task_desc_parts)
            desc = f"{prefix:<12} loss {loss_sum/loss_weight_sum:2.4f} {task_desc}"

            self.steps[mode] += 1
            logger.progress_status(desc)
            logger.progress_advance(loader.batch_size or 1)
            if lr_scheduler is not None:
                lr_scheduler.step()

        logger.progress_close()
        epoch_loss = loss_sum / max(loss_weight_sum, 1)
        epoch_cms_np = {
            task: cm.detach().cpu().numpy()
            for task, cm in epoch_cms.items()
        }
        self.log_from_cms(epoch_cms_np, epoch_loss, mode=mode, scope="epoch", step=self.epoch_step)
        self.log_confusion_tables(mode, epoch_cms_np)

        return epoch_loss, epoch_cms_np
