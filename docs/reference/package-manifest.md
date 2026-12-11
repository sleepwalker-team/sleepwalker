# Package manifest

`manifest.json` can be read without loading the serialized model.

| Field | Value |
| --- | --- |
| `format_version` | `sleepwalker-packaged-model-v4`. |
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
| `sleepwalker_commit` | Sleepwalker revision used for the export, suffixed `-dirty` if modified, or `null`. |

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
`sequence_len`, `step`, and `offset`. Multitask contracts
have `type: multitask` and a `tasks` mapping whose values use the same fields.
`step` always means the duration of one prediction; total output duration is
`sequence_len * step`. For example, eight predictions spanning 80 seconds use
`sequence_len: 8` and `step: 10s`.

`offset` is where the first prediction starts, counted from the window anchor.
The dataset's `offset_left` and `offset_right` choose the input signal around
the same anchor and do not affect it.

Packages from earlier format versions are rejected; retrain or re-export them.
