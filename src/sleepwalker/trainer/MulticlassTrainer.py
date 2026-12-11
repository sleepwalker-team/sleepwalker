"""Concrete trainer for single-head multiclass tasks.

This trainer is used by several task-specific scripts in the repository,
including sleep staging and event-detection variants that emit one or more
categorical targets per window. Tests cover class balancing behavior,
repeated-window evaluation, and prediction-frame generation.
"""

import random
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from jaxtyping import Int
from sklearn.metrics import ConfusionMatrixDisplay
from torch.utils.data import DataLoader

from sleepwalker.contract import validate_output_contract
from sleepwalker.datasets.utils import estimate_class_cnts
from sleepwalker.metrics import (
    accuracy_from_confusion_matrix,
    cohen_kappa_from_confusion_matrix,
    count_confusions,
    f1_score_from_confusion_matrix,
)
from sleepwalker.trainer.BaseTrainer import BATCHES_PER_READ, BaseTrainer
from sleepwalker.trainer.losses import class_weights_for_loss
from sleepwalker.trainer.utils.display import (
    format_confusion_table,
    render_confusion_table_grid,
)
from sleepwalker.utils import logger


class MulticlassTrainer(BaseTrainer):
    """Train and evaluate a single softmax classification head.

    Args:
        epochs: Number of training epochs.
        optimizer: Factory that builds an optimizer for the model.
        output_contract: Shared output geometry and annotation policy. Classes,
            per-prediction step, sequence length, and offset are declared here.
        loss_function: Base loss function, usually cross entropy.
        device: Torch device used for training and inference.
        warmup_device: Device used during preprocessor warmup.
        save_every: Checkpoint cadence in epochs.
        eval_every: Validation cadence in epochs.
        lr_scheduler: Optional scheduler factory.
        early_stopping: Optional validation patience in epochs.
        return_best: Whether to return the lowest-loss validation checkpoint
            instead of leaving the model at its last training epoch.
        train_transform: Optional list of augmentations, applied to each training batch on the device.
        loss_mode: Loss reweighting mode understood by
            ``class_weights_for_loss``.
        class_weights: Optional manual per-class weights.
        class_counts: Optional fixed raw counts used instead of traversing the
            training loader during warmup.
        balance_batches: Whether to reject overrepresented targets in
            ``prepare_target`` during training.
        balance_gamma: Exponent applied to the inverse-frequency acceptance
            probability during batch balancing. ``1.0`` reproduces the
            previous behavior, values above ``1.0`` make balancing more
            aggressive, and values between ``0`` and ``1`` make it weaker.
    """

    def __init__(
        self,
        *,
        epochs: int,
        optimizer: Callable[[torch.nn.Module], torch.optim.Optimizer],
        output_contract: dict[str, Any],
        loss_function: Callable[..., torch.Tensor],
        device: str = "cuda:0",
        warmup_device: str = "cpu",
        save_every: int = 10,
        eval_every: int = 10,
        lr_scheduler: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler] | None = None,
        early_stopping: int | None = None,
        return_best: bool = True,
        train_transform: list[Callable[..., Any]] | None = None,
        loss_mode: Literal["regular", "inverse", "inverse-log"] = "regular",
        class_weights: dict[str, float] | None = None,
        class_counts: dict[str, float] | None = None,
        balance_batches: bool = False,
        balance_gamma: float = 1.0,
        log_confusion_figures: bool = True,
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
            train_transform=train_transform,
        )

        validate_output_contract(output_contract)
        if output_contract["type"] != "single-head-multiclass":
            raise ValueError("MulticlassTrainer requires a single-head output contract.")
        self.output_contract = deepcopy(output_contract)
        self.classes = list(output_contract["classes"])
        self.num_classes = len(self.classes)
        self.loss_function = loss_function
        self.base_loss_function = loss_function
        self.loss_mode: Literal["regular", "inverse", "inverse-log"] = loss_mode
        self.class_weights = dict(class_weights or {})
        self.class_counts = None if class_counts is None else {label: float(count) for label, count in class_counts.items()}
        if self.class_counts is not None:
            if set(self.class_counts) != set(self.classes):
                raise ValueError(f"class_counts must contain exactly {self.classes}, got {sorted(self.class_counts)}.")
            if any(count <= 0 for count in self.class_counts.values()):
                raise ValueError("class_counts values must be positive.")
        self.estimated_class_counts = None
        self.balance_batches = balance_batches
        self.balance_gamma = float(balance_gamma)
        self.log_confusion_figures = bool(log_confusion_figures)

    def keep_balanced_target(self, target: torch.Tensor, class_cnts: list[float]) -> bool:
        target_arr = target.detach().cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
        if target_arr.ndim == 0:
            target_indices = [int(target_arr.item())]
        elif target_arr.ndim == 1:
            target_indices = [int(np.argmax(target_arr))]
        elif target_arr.ndim == 2:
            target_indices = np.argmax(target_arr, axis=-1).tolist()
        else:
            raise ValueError(f"Expected multiclass target with ndim <= 2, got shape {target_arr.shape}.")

        probas = np.asarray(class_cnts, dtype=float)
        if probas.ndim != 1 or len(probas) == 0:
            raise ValueError("class_cnts must be a non-empty 1D sequence.")
        if any(target_idx < 0 or target_idx >= len(probas) for target_idx in target_indices):
            raise ValueError(f"Target indices {target_indices} out of range for {len(probas)} classes.")

        probas = probas / probas.sum()
        raw_keep_prob = min(float(np.clip(probas.min() / probas[target_idx], 0.0, 1.0)) for target_idx in target_indices)
        keep_prob = float(np.clip(raw_keep_prob ** self.balance_gamma, 0.0, 1.0))
        return random.random() <= keep_prob

    def wrap_prepare_target_for_balancing(self, prepare_target: Callable[..., Any], class_cnts: list[float]) -> Callable[..., Any]:
        def wrapped_prepare_target(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
            prepared_target = prepare_target(*args, **kwargs)
            if prepared_target is None:
                return None
            if not isinstance(prepared_target, dict):
                raise ValueError(f"prepare_target must return dict or None, but received {type(prepared_target)}.")
            if "target" not in prepared_target:
                raise ValueError("Balanced multiclass training requires prepare_target to return a 'target' entry.")
            if not self.keep_balanced_target(prepared_target["target"], class_cnts):
                return None
            return prepared_target

        return wrapped_prepare_target

    def warmup_trainer(self, data_loader: DataLoader, device: str = "cuda") -> None:
        """Prepare class weighting and optional batch balancing.

        Notes:
            Batch balancing only applies to datasets that expose a mutable
            ``prepare_target_callback``. Tests explicitly cover the repeat and
            balancing paths.
        """
        dataset: Any = data_loader.dataset

        class_cnts = self.class_counts if self.class_counts is not None else self.estimated_class_counts
        if (self.balance_batches or self.loss_mode != "regular") and class_cnts is None:
            class_cnts = estimate_class_cnts(data_loader, classes=self.classes)
            self.estimated_class_counts = class_cnts
            logger.info(f"Class counts are {class_cnts}")
        elif class_cnts is not None:
            logger.info(f"Using configured class counts: {class_cnts}")

        if self.balance_batches and class_cnts is not None:
            current_datasets = dataset.datasets if hasattr(dataset, "datasets") else [dataset]
            can_balance_batches = True
            for current_ds in current_datasets:
                if not hasattr(current_ds, "prepare_target_callback"):
                    logger.warning(
                        "Ignoring balance_batches because the training dataset does not expose "
                        f"a mutable prepare_target_callback. Found {type(current_ds).__name__}. "
                        "Batch balancing only works for live EDF-backed datasets, not frozen numpy caches."
                    )
                    can_balance_batches = False
                    break
                base_callback = getattr(current_ds, "_base_prepare_target_callback", current_ds.prepare_target_callback)
                if base_callback is None:
                    raise ValueError("balance_batches requires a prepare_target callback on the training dataset.")
            if can_balance_batches:
                for current_ds in current_datasets:
                    base_callback = getattr(current_ds, "_base_prepare_target_callback", current_ds.prepare_target_callback)
                    current_ds._base_prepare_target_callback = base_callback
                    current_ds.prepare_target_callback = self.wrap_prepare_target_for_balancing(
                        base_callback,
                        [class_cnts.get(c, 1.0) for c in self.classes],
                    )

        if self.loss_mode != "regular":
            if class_cnts is None:
                raise ValueError("class counts are required for non-regular multiclass loss modes.")
            class_weights = class_weights_for_loss(self.class_weights, class_cnts, self.loss_mode)
        else:
            class_weights = self.class_weights

        if len(class_weights) > 0:
            weights_torch = torch.tensor([class_weights.get(c, 1) for c in self.classes], device=self.device)
            self.loss_function = partial(self.base_loss_function, weight=weights_torch)
        else:
            self.loss_function = self.base_loss_function

    def log_from_cm(self, cm: Int[np.ndarray, "classes classes"], loss_value: float, *, mode: str, scope: str = "batch", step:int = 0, show_cm:bool = False) -> None:
        """Centralized metric logging from confusion matrix."""
        total = cm.sum()
        if total == 0:
            return

        acc = accuracy_from_confusion_matrix(cm)
        f1_micro = f1_score_from_confusion_matrix(cm, macro=False)
        f1_macro = f1_score_from_confusion_matrix(cm, macro=True)
        kappa = cohen_kappa_from_confusion_matrix(cm)
        logger.metric(f"{scope}/{mode}/accuracy", acc, step=step)
        logger.metric(f"{scope}/{mode}/f1_micro", f1_micro, step=step)
        logger.metric(f"{scope}/{mode}/f1_macro", f1_macro, step=step)
        logger.metric(f"{scope}/{mode}/coehns_kappa", kappa, step=step)
        logger.metric(f"{scope}/{mode}/loss", float(loss_value), step=step)
        if show_cm:
            fig, ax = plt.subplots(figsize=(max(6, len(self.classes)), max(5, len(self.classes) * 0.8)))
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.classes)
            disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
            ax.set_title(f"{scope} confusion matrix {mode} {step} ")
            fig.tight_layout()
            logger.figure(f"{mode}_cm_{scope}_{step}", fig)
            plt.close(fig)
            logger.info(render_confusion_table_grid([format_confusion_table(self.classes, cm)], header=f"{mode.upper()} confusion matrix", n_cols=1))

    def read_batches(self, unread: list[tuple[torch.Tensor, torch.Tensor]], cm_sum: Int[np.ndarray, "classes classes"], mode: str) -> float:
        """Read the results of finished batches from the GPU and log them.

        Adds the confusion matrices to ``cm_sum``.

        Returns:
            The summed loss over all predictions.
        """
        loss_sum = 0.0
        for loss, cm in unread:
            loss_value, counts = loss.item(), cm.cpu().numpy()
            cm_sum += counts
            loss_sum += loss_value * int(counts.sum())
            self.log_from_cm(counts, loss_value, mode=mode, scope="batch", step=self.steps[mode], show_cm=False)
            self.steps[mode] += 1
        unread.clear()
        return loss_sum

    def describe_progress(self, prefix: str, loss_sum: float, cm_sum: Int[np.ndarray, "classes classes"]) -> str:
        return f"{prefix:<12} {loss_sum / max(cm_sum.sum(), 1):2.4f} acc {accuracy_from_confusion_matrix(cm_sum) * 100:2.3f} " \
               f"f1 (mi/ma) {f1_score_from_confusion_matrix(cm_sum, macro=False):1.4f}/{f1_score_from_confusion_matrix(cm_sum, macro=True):1.4f} κ {cohen_kappa_from_confusion_matrix(cm_sum):2.3f}"

    def run_epoch(self, loader: DataLoader, opt: torch.optim.Optimizer | None, model: torch.nn.Module, prefix: str = "", lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None) -> tuple[float, Int[np.ndarray, "classes classes"]]:
        """Run one train, validation, or test epoch.

        Args:
            loader: Dataloader producing batch dictionaries with ``data`` and
                one-hot ``target`` fields.
            opt: Optimizer for training epochs, or ``None`` during evaluation.
            model: Model instance to execute.
            prefix: Progress-label prefix used to infer the logging mode.
            lr_scheduler: Scheduler stepped after every batch.

        Returns:
            A tuple ``(epoch_loss, confusion_matrix)``.
        """
        target_step_resolution = pd.to_timedelta(self.output_contract["step"])
        epoch_len_s = getattr(model, "epoch_len_s", None)
        if epoch_len_s is not None:
            model_step_resolution = pd.to_timedelta(epoch_len_s, unit="s")
            if model_step_resolution != target_step_resolution:
                raise ValueError(f"Model epoch_len={model_step_resolution} does not match output step={target_step_resolution}.")
        logger.progress_start(total=len(loader) * loader.batch_size, desc=prefix, leave=True)

        loss_sum = 0.0
        cm_sum = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        unread = []
        mode = "train" if "TRAIN" in prefix else "val" if "VAL" in prefix else "test"
        for batch in loader:
            if batch is None:
                continue
            logger.batch_received(batch)
            if opt is not None:
                opt.zero_grad(set_to_none=True)

            x = batch["data"].to(self.device, non_blocking=True)
            if opt is not None:
                x = self.apply_train_transform(x)
            logits = model(x)
            y = batch["target"].to(self.device, non_blocking=True)

            expected_shape = (y.shape[0], self.output_contract["sequence_len"], self.num_classes)
            if tuple(logits.shape) != expected_shape:
                raise ValueError(f"Expected model logits shaped {expected_shape} ([B, S, C]), got {tuple(logits.shape)}.")
            if tuple(y.shape) != expected_shape:
                raise ValueError(f"Expected targets shaped {expected_shape} ([B, S, C]), got {tuple(y.shape)}. Configure the dataset prepare_target callback with the same sequence_len as the trainer.")
            target_mask = batch.get("target_mask")
            if target_mask is None:
                loss = self.loss_function(logits.transpose(1, 2), y.transpose(1, 2))
            else:
                target_mask = target_mask.to(self.device, dtype=torch.bool, non_blocking=True)
                if tuple(target_mask.shape) != tuple(y.shape[:2]):
                    raise ValueError(f"Expected target_mask shaped {tuple(y.shape[:2])} ([B, S]), got {tuple(target_mask.shape)}.")
                step_loss = self.loss_function(logits.transpose(1, 2), y.transpose(1, 2), reduction="none")
                if tuple(step_loss.shape) != tuple(target_mask.shape):
                    raise ValueError(f"Masked multiclass loss must return [B, S], got {tuple(step_loss.shape)}.")
                loss = torch.where(target_mask, step_loss, 0).sum() / target_mask.sum()

            if opt is not None:
                loss.backward()
                opt.step()

            unread.append((loss.detach(), count_confusions(y.argmax(dim=-1), logits.argmax(dim=-1), self.num_classes, valid=target_mask)))
            if len(unread) == BATCHES_PER_READ:
                loss_sum += self.read_batches(unread, cm_sum, mode)
                logger.progress_status(self.describe_progress(prefix, loss_sum, cm_sum))
            logger.progress_advance(loader.batch_size or 1)
            if lr_scheduler is not None:
                lr_scheduler.step()

        loss_sum += self.read_batches(unread, cm_sum, mode)
        logger.progress_status(self.describe_progress(prefix, loss_sum, cm_sum))
        logger.progress_close()
        epoch_loss = loss_sum / max(int(cm_sum.sum()), 1)
        self.log_from_cm(cm_sum, epoch_loss, mode=mode, scope="epoch", step=self.epoch_step, show_cm=self.log_confusion_figures)


        return epoch_loss, cm_sum
