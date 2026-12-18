# Trainers and targets

Gradient trainers own the loss, optimizer, schedule, epochs, validation and checkpointing around a model's forward pass. The independent `BatchTrainer` freezes an embedding model, extracts aligned rows and fits a native estimator without an optimizer or epoch lifecycle. See [batch training](batch-training.md) for storage, validation, resume and export contracts, and [Train a multiclass model](../how-to/train-multiclass.md) for gradient training.

## Trainer classes

### `BatchTrainer`

::: sleepwalker.trainer.BatchTrainer.BatchTrainer
    options:
      show_root_heading: false
      members:
        - fit
        - test
        - save_checkpoint
        - load_checkpoint

### `BaseTrainer` {#base-trainer}

::: sleepwalker.trainer.BaseTrainer.BaseTrainer
    options:
      show_root_heading: false
      members:
        - fit
        - test
        - run_epoch
        - warmup_trainer
        - set_loader_epoch
        - validate_training_state
        - save_checkpoint
        - load_checkpoint

### `MulticlassTrainer` {#multiclass-trainer}

::: sleepwalker.trainer.MulticlassTrainer.MulticlassTrainer
    options:
      show_root_heading: false
      members:
        - fit
        - test
        - output_contract

### `MultiLabelTrainer` {#multilabel-trainer}

::: sleepwalker.trainer.MultiLabelTrainer.MultiLabelTrainer
    options:
      show_root_heading: false
      members:
        - fit
        - test
        - output_contract
        - run_epoch

### `MaskedAutoencoderTrainer` {#masked-autoencoder-trainer}

::: sleepwalker.trainer.MaskedAutoencoderTrainer.MaskedAutoencoderTrainer
    options:
      show_root_heading: false

## Target preparation

`prepare_target` plugs into the dataset's `prepare_target` slot. It receives the label-activity window (`target`, optional `target_extra`) and returns a prepared payload dictionary or `None` to reject the candidate. See [Loading data with labels](../how-to/data.md#loading-data-with-labels) and [Multilabel targets](../how-to/multilabel.md).

### `prepare_target()` {#prepare-target}

::: sleepwalker.trainer.utils.targets.prepare_target
    options:
      show_root_heading: false

## Loss helpers

### `class_weights_for_loss()` {#class-weights-for-loss}

::: sleepwalker.trainer.losses.class_weights_for_loss
    options:
      show_root_heading: false

### `build_multilabel_task_masks()` {#build-multilabel-task-masks}

::: sleepwalker.trainer.losses.build_multilabel_task_masks
    options:
      show_root_heading: false

### `estimate_multilabel_class_cnts()` {#estimate-multilabel-class-cnts}

::: sleepwalker.trainer.losses.estimate_multilabel_class_cnts
    options:
      show_root_heading: false
