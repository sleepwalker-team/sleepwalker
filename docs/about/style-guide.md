# Style guide

Code in Sleepwalker should look as if one person wrote it. A reader who knows one model or dataset then knows where to look in the next one, and a pull request shows only what is new.

`make lint` checks every rule on this page. Nothing here needs to be memorized: write the code, run the check, fix what it reports. The base is the [Google Python style guide](https://google.github.io/styleguide/pyguide.html). Small rules about spacing, import order and naming are left to the tool.

## Structure

### Models follow one layout

Building blocks come first, the model class last. Its methods appear in the order in which data meets them.

```python
class ConvBlock(nn.Module): ...


class MyModel(BaseModel, EmbeddingModel, ClassifierModel):
    def __init__(self, *, ts_len: int, n_channels: int, classes: list[str] | None = None) -> None: ...

    def encode(self, x): ...         # preprocessed input -> features
    def feature_dim(self): ...       # number of features
    def input_spec(self): ...        # expected input shape
    def compute(self, x): ...        # preprocessed input -> predictions
```

Helper methods may stand in between. *Checked by `house_rules.py`.*

### Datasets follow one layout

Functions that read files come first, the dataset class last.

```python
def read_xml(path: str) -> pd.DataFrame: ...


class MyCohort(BaseDataset):
    def identify_patient(recording_path): ...   # static; only if one person has several recordings
    def __init__(self, **kwargs): ...
    def has_extra_target(self): ...             # only with a second annotator
    def get_extra_event_df(self, ...): ...      # only with a second annotator
    def supported_events(self): ...             # labels this reader can return
    def get_event_df(self, ...): ...            # the annotation table
```

*Checked by `house_rules.py`.*

### Imports point one way

Every package may use the ones to its left, never those to its right. Each part can then be read without knowing what is built on top of it.

```text
utils, metrics, contract → core → datasets → models, config → training → trainer → deployment → trainer/Run.py → cli
```

If two packages need the same function, move it into the one further left. *Checked by `house_rules.py`.*

### Arguments are passed by name

A function takes at most five arguments by position, and a call never passes a bare `True` or `False`.

```python
ConvBlock(16, 32, nn.ELU, True, 0.1, 5, "regular")                                     # bad
ConvBlock(16, 32, activation=nn.ELU, norm=True, dropout_p=0.1, kernel_size=5, conv="regular")  # good
```

Write `*` in the signature to require names for everything after it: `def __init__(self, *, fs, lowcut)`. *Checked by Ruff `PLR0917`, `FBT003`.*

### Functions stay simple

A function with more than 15 branches is hard to follow. Split it. *Checked by Ruff `C901`.*

## Explicit code

### Annotate every function

The annotations are the documentation that cannot go out of date. *Checked by Ruff `ANN` and Pyright.*

### Name the shape of a tensor

`forward`, `encode` and `compute` of a model, and the losses, state their shapes with [jaxtyping](https://docs.kidger.site/jaxtyping/).

```python
def encode(self, x: torch.Tensor) -> torch.Tensor:                                                   # bad
def encode(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch features"]:  # good
```

The same name means the same size within one call. `Int` and `Bool` cover other types. Start a single name with a space (`" batch"`), or Ruff reads it as a variable. The tests check shapes on every call; training does not. *Checked by `house_rules.py`.*

### Name the axes when you reorder a tensor

A wrong axis order can still give the right shape, so nothing crashes.

```python
x.permute(0, 2, 1).reshape(b * c, -1)                         # bad
rearrange(x, "batch time channels -> (batch channels) time")  # good
```

The same goes for `squeeze`: a bare `x.squeeze()` also drops the batch axis when a batch has one sample. Write `x.squeeze(-1)`. *Checked by `house_rules.py`.*

### Class members always exist

Set every member in `__init__`, to `None` if there is no value yet.

```python
scale = getattr(self, "scale", None)  # bad
scale = self.scale                    # good
```

*Checked by `house_rules.py`.*

### Call the model, not `compute`

`model(x)` runs the model's preprocessors. `model.compute(x)` skips them and returns wrong numbers. *Checked by `house_rules.py`.*

## Loud errors

### Never swallow an error

```python
try:
    signal = read(path)
except Exception:  # bad: hides every mistake
    signal = None
```

Catch the one error you expect, or let it crash. *Checked by Ruff `BLE`, `S110`, `S112`.*

### Raise, do not assert

Python can switch `assert` off, and its message rarely helps. Outside tests, raise an error that says what was wrong.

```python
assert 0 < p < 1                                           # bad
raise ValueError(f"p must be between 0 and 1, got {p}.")   # good
```

*Checked by Ruff `S101`.*

### Do not accept arguments you ignore

```python
def __init__(self, sigma: float = 0.1, **kwargs): ...  # bad: GaussianNoise(sigm=0.5) runs with sigma 0.1
def __init__(self, sigma: float = 0.1): ...            # good: raises a TypeError
```

Passing `**kwargs` on to another function is fine. *Checked by `house_rules.py`.*

## Fast code

One night has millions of samples and a run has millions of windows, so a slow line in the wrong place costs days. Elsewhere, prefer the code that is easier to read. The speedups below were measured on one CPU and are only meant as a rough guide.

### Compute on whole columns

```python
df.apply(lambda row: start + pd.to_timedelta(f"{row.Epoch * 30} s"), axis=1)  # bad
start + pd.to_timedelta(df["Epoch"] * 30, unit="s")                           # good, 77x faster
```

If a loop is easier to read, use `itertuples`, which is 35x faster than `iterrows`. *Checked by `house_rules.py`.*

### Collect in a list, join once

`np.append` and `pd.concat` copy everything they already hold.

```python
for night in nights:
    table = pd.concat([table, read(night)])              # bad
table = pd.concat([read(night) for night in nights])     # good
```

*Checked by `house_rules.py` and, for lists built with `append`, by Ruff `PERF`.*

### Stack arrays before making a tensor

```python
torch.tensor(list_of_arrays)                # bad
torch.from_numpy(np.stack(list_of_arrays))  # good, over 1000x faster
```

*Checked in the tests: PyTorch's warning about this is an error there.*

### Create a tensor where it is needed

```python
torch.zeros(n).to(x.device)        # bad: built on the CPU, then copied
torch.zeros(n, device=x.device)    # good
```

*Checked by `house_rules.py`.*

### Do not wait for the GPU in every batch

Python normally runs ahead of the GPU. `.item()`, `.cpu()`, `.numpy()` and `.tolist()` make it stop until the GPU is done.

```python
for batch in loader:
    loss.backward()
    total += loss.item()              # bad
    unread.append(loss.detach())      # good: read_batches() reads 50 of them at once
```

*Checked by `house_rules.py` in loops that call `backward`.* `if tensor.any():` and `x[mask]` wait too, but no tool finds them.

## Comments and docstrings

### No docstring is better than a wrong one

Docstrings are optional. If there is one, it has a one-line summary and Google sections, and it describes only what exists.

```python
def trim(table: pd.DataFrame, keep: Sequence[str]) -> pd.DataFrame:
    """Cut everything before the first and after the last kept event.

    Args:
        table: Events with Label, Starttime and Endtime.
        keep: Labels that mark the part to keep.
    """
```

*Checked by Ruff `D`, `DOC` and `house_rules.py`.*

### Delete old code

Git remembers it. Commented-out code only makes readers wonder. *Checked by Ruff `ERA`.*

## When a rule is wrong

Turn it off for that one line, by name: `# noqa: A002` or `# pyright: ignore[reportArgumentType]`. Do not silence a real error, and do not turn a rule off for the whole project. *Checked by Ruff `RUF100`, `PGH`.*

Line length, formatting, file names and names of local variables (`B, T, C = x.shape`) are up to you. There is no formatter; do not reformat code you are not changing.
