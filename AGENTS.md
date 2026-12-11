Sleepwalker trains, packages and runs sleep models on EDF recordings.

# Before you finish

Run `make check` (style, types, example configs, tests; under a minute, no GPU). CI runs the same command. Setup: `pip install -e ".[dev]"`.
The machines are shared. Do not start training, benchmarks or GPU jobs unless asked, and then only on the GPU you were given.
Check your own YAML with `sleepwalker check config.yml`. It opens no recordings.
If you change behavior, update the page in `docs/` that describes it in the same change.

# Where things are

All code is in `src/sleepwalker/`:
- `core/signal.py`: read and resample EDF signals
- `datasets/`: one file per dataset. `Basedataset.py` holds windows, channels and annotations; `events.py` annotation tables; `normalizer/` signal processing
- `models/`: networks. `models/preprocessors/` run inside the model, on tensors
- `trainer/`: optimization, losses and metrics. `Run.py` is the entry point; `utils/targets.py` turns annotations into targets
- `training/`: loaders, samplers, annotation callbacks, file selection
- `deployment/`: output contract, model packages, prediction, evaluation
- `cli/` and `config.py`: turn YAML into the objects above. Everything must also work from Python without YAML

A run flows: dataset reader → `prepare_annotations` → `prepare_target` → model → trainer → package → `predict_patient`.
The output contract (`deployment/contract.py`) defines classes and timing once, for targets, predictions and packages. `offset` counts from the window anchor.

# Easy to get wrong without an error

- Split by patient, never by window. Several nights of one person belong to the same split.
- Fit statistics and class counts on training data only.
- A missing or partial annotation is unknown, not negative.
- Never guess a unit, sampling rate or time zone. Raise instead.
- Class order comes from the output contract, never from the labels found in the data.

# Tests

The suite is small on purpose. Add a test only when a mistake would change results without crashing: labels, timing, units, splits, metrics, saved models. Do not test constructors, error wording, or what Pyright already checks. Never weaken or delete a test to make it pass.

# Style

Annotate every function. Do not add `# noqa` or `# pyright: ignore` to silence a real error.
Give tensors and arrays a shape where they cross a function boundary (models, losses, targets, metrics): `Float[torch.Tensor, "batch steps classes"]`, with `Int` or `Bool` for other types. The same name means the same size within one call. Start a single name with a space (`" batch"`) so Ruff reads it as text.
The tests check all annotations while they run; training does not. So code no test runs is unchecked: add a new model to `tests/test_models.py`. A shape cannot tell a wrong `reshape` from a right `permute`; check the values too.

This is a repository for research code. As such, the main goals are
- Flexible and easy-to-understand code
- Fewer abstractions are typically good, unless directly called for
- APIs may break; there is no need for backwards compatibility unless directly specified
- Code should fail loud and early
- Imports are to be done at the top of the file; no in-function imports
- Do not use leading underscores in function names
- Do not force a line wrap for overly long lines
- If the user wants to plan or discuss an implementation, do not start implementing it. Give a brief summary of your plan
- Do not use getattr inside a class for its own class members. Class members should always exist and be set to a correct value. In the worst case, class members are set to None in the respective ctor
