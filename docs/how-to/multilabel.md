# Multitask output contracts

A multitask classifier returns a mapping from task names to logits of shape
`[batch, sequence_len, classes]`. Define output geometry and annotation policy
once, then use it for target preparation, training, composition, and export.

```yaml
output_contract:
  type: multitask
  tasks:
    sleep:
      classes: [wake, n1, n2, n3, rem]
      sequence_len: 1
      step: 30s
      offset: 5s
      default: null
    breathing:
      classes: [apnea, hypopnea, regular]
      sequence_len: 8
      step: 5s
      offset: 0s
      default: regular
      percentage: 0.5
      soft_boundaries: true

data:
  # Include the dataset, channels, annotations, and split settings here.
  prepare_target:
    name: sleepwalker.trainer.utils.targets.prepare_target

trainer:
  name: sleepwalker.trainer.MultiLabelTrainer.MultiLabelTrainer
  epochs: 10
  optimizer:
    name: torch.optim.Adam
    lr: 0.001
  task_losses:
    sleep:
      loss_function: torch.nn.functional.cross_entropy
    breathing:
      loss_function: torch.nn.functional.cross_entropy
      task_weight: 1.0
```

`step` is per prediction: the breathing output covers 8 × 5 s = 40 s.
`offset` is explicit, so the sleep prediction covers [5 s, 35 s). The dataset
must supply annotations covering these intervals. There is no automatic
centering or normalization pass that changes these declarations.

The CLI supplies `output_contract` to the trainer and target callback. Python
callers use the same mapping explicitly:

```python
from functools import partial
from sleepwalker.trainer.utils.targets import prepare_target
from sleepwalker.trainer.MultiLabelTrainer import MultiLabelTrainer

callback = partial(prepare_target, output_contract=output_contract,
                   annotation_labels=annotation_labels)
trainer = MultiLabelTrainer(output_contract=output_contract,
                            task_losses=task_losses,
                            epochs=10, optimizer=optimizer_factory)
```

## Annotation policy

`default` names the fallback class. `percentage` specifies the activity threshold
(default 0.5). `soft_boundaries` uses fractional coverage instead of hard labels.
`step_mask` selects eligible prediction steps, and `filters` select eligible
annotation windows. These settings are saved with the output contract and used
by evaluation. Evaluation may explicitly override annotation policy while
retaining the model's output geometry.

Targets are padded to `[batch, tasks, max_steps, max_classes]`, with a
`target_mask` of shape `[batch, tasks, max_steps]`. Task order follows the contract.
Ambiguous training samples are rejected; evaluation retains invalid steps with
false mask entries. Lower-level `build_multitask_target()` and
`prepare_multitask_target()` accept the contract's `tasks` mapping directly.

## Loss settings and learned state

`task_losses` contains only `loss_function`, `loss_mode`, `class_counts`,
`class_weights`, and `task_weight`. It contains no target geometry.
`balance_batches=True` uses configured or estimated class counts to bind
frequency-based acceptance to the target callback. Estimated counts are saved
in `estimated_class_counts`; the supplied output contract and loss configuration
are not rewritten. `condition_task`, `condition_labels`, and `conditioned_tasks`
can restrict loss computation using another task's labels.

The model must return the declared task names, class order, and sequence lengths.
`ProbabilityCompositionModel` provides this interface for composed experts.
The joint configuration under `literature/foundation/sleepwalker/configs/`
shows the full configuration flow.
