# Package manifest

`manifest.json` can be read without loading the serialized model.

| Field | Value |
| --- | --- |
| `format_version` | `sleepwalker-packaged-model-v2`. |
| `name` | Name supplied during export. |
| `task` | Single-head task name, or `null`. |
| `payload` | Serialized payload filename, currently `model.pt`. |
| `sha256` | SHA256 digest of the payload. |
| `model_class` | Fully qualified Python class of the model. |
| `dataset_class` | Fully qualified Python class of the saved dataset. |
| `capabilities` | Available outputs: `classification`, `embeddings`, or both. |
| `input_channels` | Ordered logical inputs, or inputs grouped by graph node. |
| `output_contract` | Class order and output timing, or `null`. |
| `config` | JSON-compatible metadata supplied to the exporter. |
| `git_commit` | Source revision detected during export, when available. |

Example:

```python
import json
from pathlib import Path


manifest = json.loads(Path("artifacts/model/manifest.json").read_text())
print(manifest["input_channels"])
print(manifest["output_contract"])
```

The digest detects file changes; it does not make `model.pt` safe. Only load packages from a trusted source.

## Output contracts

Single-head contracts have `type: single-head-multiclass`, `classes`,
`sequence_len`, `step`, and optional `offset` (default `0s`). Multitask contracts
have `type: multitask` and a `tasks` mapping whose values use the same fields.
`step` always means the duration of one prediction; total output duration is
`sequence_len * step`. For example, eight predictions spanning 80 seconds use
`sequence_len: 8` and `step: 10s`.

Version 1 packages are rejected. Re-export from a compatible checkout after
updating the model and output contract; the loader no longer mutates old dataset
or timing fields. Trainer target-preparation arguments retain their existing
`target_resolution` / `target_offset` API and export the normalized contract.
