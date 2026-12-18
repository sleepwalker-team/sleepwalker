# What Sleepwalker is

Sleepwalker is a Python framework for machine learning on sleep recordings. It trains models, saves them as packages, and runs packages on new recordings. Research projects import it. Their experiment configs, data splits and results live in their own repositories, not here.

A sleep recording (polysomnography) is one night of one patient: up to a few dozen signals such as EEG, airflow or oxygen saturation, stored in an EDF file. Experts annotate it, usually in a second file: a sleep stage (wake, N1, N2, N3, REM) for every 30 seconds, and events such as arousals, apneas or desaturations with a start and an end. Models predict these annotations from the signals.

Most of the code exists because the data is messy:
- Every cohort names its channels differently, uses other units and sampling rates, and has its own annotation format. One dataset class per cohort hides this.
- Cohorts reach terabytes. Signals are read from disk window by window, never all at once.
- A trained model is useless without the exact preparation of its input. A package therefore saves the weights together with channels, units, filters and windows.

# How it works

1. **Read.** A dataset class reads EDF files and turns the cohort's annotations into one table: `Label`, `Starttime`, `Endtime`. `ChannelConfig` lists which physical channels may serve as one model input, and how to convert and filter them.
2. **Prepare annotations.** `prepare_annotations` runs once per recording: rename, merge or trim events, or reject the recording.
3. **Cut windows.** `initialize(files)` places an *anchor* every `stride` seconds. The signal window reaches from `offset_left` before the anchor to `offset_right` after it.
4. **Build targets.** `prepare_target` turns the annotations of one window into labels, or rejects the window.
5. **Train.** The model gets `[batch, time, channels]`, applies its own preprocessors, and predicts. The trainer owns loss, optimizer and metrics. `run(RunCfg(...))` connects everything and tests the result.
6. **Package and predict.** `PackagedModel.load(path).predict_patient("night.edf")` prepares the recording as in training, needs no annotations, and returns a table with one row per prediction.

The **output contract** ties steps 4 to 6 together. It states the classes, their order, and when each prediction starts and how long it lasts (`offset`, `step`, `sequence_len`). `offset` counts from the anchor. It says nothing about the input window.

All of this works from plain Python. The command line builds the same objects from YAML: `name:` is the class or function to import, the other keys are its arguments. The model also receives what the dataset already knows, such as `n_channels`, `ts_len` and `classes`. `configs/examples/` holds working configs.

# Where things are

In `src/sleepwalker/`:
- `core/signal.py`: read and resample EDF signals
- `datasets/`: one file per cohort. `Basedataset.py` holds channels, annotations and windows; `events.py` the annotation tables; `normalizer/` the signal filters and unit conversion
- `models/`: networks. `models/preprocessors/` are the steps that run inside a model
- `trainer/`: training, losses and metrics. `Run.py` is the entry point; `utils/targets.py` builds targets
- `training/`: loaders, samplers, annotation callbacks, file selection
- `contract.py`: the output contract
- `deployment/`: `package.py` packages and prediction, `evaluation.py` test metrics
- `cli/` and `config.py`: YAML and the command line

To learn more, read `docs/how-to/overview.md` (what runs when), `docs/how-to/data.md` (datasets), `docs/how-to/models.md` (adding a model), `docs/reference/events.md` (annotation labels).

# How to work here

This is research code, so the main goals are
- Flexible and easy-to-understand code
- Fewer abstractions are typically good, unless directly called for
- APIs may break; there is no need for backwards compatibility unless directly specified
- Code should fail loud and early
- Imports are to be done at the top of the file; no in-function imports
- Ask before adding a dependency or framework, such as Lightning or Hugging Face
- If the user wants to plan or discuss an implementation, do not start implementing it. Give a brief summary of your plan

Run `make check` before you finish; CI runs the same. It checks style, types, the example configs and the tests in under a minute, without a GPU. Setup: `pip install -e ".[dev]"`. Read `docs/about/style-guide.md` before adding a model, a dataset or a module: it shows the fixed layout of each and which package may import which. The tool checks all of it. Do not silence a real error with `# noqa` or `# pyright: ignore`.

Check your own configs with `sleepwalker check config.yml`; it opens no recordings. If you change behavior, update the page in `docs/` that describes it. If that page no longer holds and you cannot fix it, delete the wrong part.

# Mistakes that raise no error

These make results wrong while everything seems to work:
- Splitting by window. Split by patient, and keep several nights of one person in the same split.
- Computing statistics or class counts on validation or test data. Use training data only.
- Counting a missing annotation as negative. It is unknown.
- Guessing a unit, sampling rate or time zone. Raise instead.
- Taking the class order from the labels found in the data. Take it from the output contract.
- Reshaping a tensor along the wrong axes. `reshape` and `permute` can give the same shape but different values, so check the values.

# Tests

The suite is small on purpose. Add a test only when a mistake would change results without crashing: labels, timing, units, splits, metrics, saved models. Do not test constructors, error wording, or what Pyright already checks. Never weaken or delete a test to make it pass.

Tensor shapes in annotations, such as `Float[torch.Tensor, "batch time channels"]`, are checked only while tests run. Add a new model to `tests/test_models.py`, or nothing checks it.
