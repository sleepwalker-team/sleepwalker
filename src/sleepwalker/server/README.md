# Sleepwalker API

Runs Sleepwalker models on sleep recordings and lets a client view signals and
predictions, correct them and export the result:

```text
upload EDF -> run inference (job) -> view signals + predictions -> correct -> export -> delete
```

Everything is temporary by design: sessions live in memory and on disk under a
temporary directory, and expire after 2 hours without access. A session survives
a restart only if it was exported as a workspace and imported again.

The API is completely separate from any UI. Every client talks to it over HTTP.
The current browser UI is one such client and [ui/README.md](../../../ui/README.md) describes how to start it.

## Start

From the repository root, in one venv with the framework installed:

```bash
python -m pip install -e . -r src/sleepwalker/server/requirements.txt

python -m sleepwalker.server \
  --models src/sleepwalker/server/models \
  --device cuda --batch-size 1
```

`--device cuda` needs a CUDA build of Torch in the venv and a visible GPU
(`nvidia-smi`); otherwise the server refuses to start. Without a GPU, use
`--device cpu`; that is also the default.

Without `--models` the server runs without inference. It listens on
`127.0.0.1:6006` and has no authentication, so do not expose it to a network.
Interactive API docs are at `/docs`.

## Endpoints

All paths start with `/api/v1`, except `/health`.

| Method and path | Purpose | Response |
| --- | --- | --- |
| `GET /health` | Liveness check | 200 |
| `GET /models` | List available models | 200 |
| `GET /models/{id}` | One model | 200 |
| `POST /sessions` | Upload a study (`files`, multipart) | 201 session |
| `GET /sessions/{id}` | Session state, recording metadata, predictions (one per model run) | 200 |
| `DELETE /sessions/{id}` | Cancel its jobs and delete all its data | 204 |
| `POST /sessions/{id}/inference` | Start models: `{"models": ["id"], "channel_map": {...}}` | 202 job |
| `GET /sessions/{id}/predictions/{prediction_id}?start=&end=&max_points=&corrected=` | One prediction in a time window; corrected=True includes corrections of user | 200 |
| `GET /sessions/{id}/predictions?time=` | Every prediction's interval at one time | 200 |
| `GET /sessions/{id}/signals` | Signals of the recording and their metadata | 200 |
| `GET /sessions/{id}/signals/{signal}?start=&end=&max_points=` | Reduced signal data | 200 |
| `GET /sessions/{id}/corrections` | Edit history and corrections in effect | 200 |
| `POST /sessions/{id}/corrections` | `set_label`, `add_event`, `delete_event`, `revert` | 201 |
| `POST /sessions/{id}/exports` | Start an export | 202 export (with `job_id`) |
| `GET /exports/{id}` | Export state | 200 |
| `GET /exports/{id}/download` | Download a finished export | 200 file |
| `POST /sessions/import` | Upload a workspace (`bundle`, multipart) | 202 job (with `session_id`) |
| `GET /jobs/{id}` | Job state | 200 |
| `GET /jobs/{id}/events` | Live job updates (SSE) | 200 stream |
| `POST /jobs/{id}/cancel` | Request cancellation | 202 |

Times are seconds since the start of the recording; see [Time and intervals](#time-and-intervals).
`/docs` describes every parameter and shows example responses. Errors always look like this:

```json
{"error": {"code": "SESSION_NOT_FOUND", "message": "Session not found.", "details": null}}
```

## Code map

`api/` only translates between HTTP and the other folders.

```text
server/
  __main__.py   command line entry point
  app.py        create_app: builds all objects and connects them
  models/       trained model packages
  api/          everything about HTTP
  core/         what every session needs
  recording/    the uploaded study
  inference/    finding and running models
  results/      predictions and what is done with them
```

| Module | Contains |
| --- | --- |
| `app.py` | `create_app` wiring, startup and periodic cleanup |
| `api/*.py` | One router per topic; `api/corrections.py` serves the correction edits |
| `api/deps.py` | Dependencies for routes, e.g. `SessionDep` (404 if unknown) |
| `api/errors.py` | `APIError`, its helpers and the error format |
| `api/schemas.py` | All request and response models |
| `core/sessions.py` | `Session`, TTL handling |
| `core/jobs.py` | Job states, `JobExecutor`, SSE mailbox |
| `core/storage.py` | Temporary files on disk |
| `core/lifecycle.py` | Deletes everything belonging to a session |
| `recording/study.py` | Recognise and validate uploaded files |
| `recording/signals.py` | Bounded EDF range reads for REST |
| `recording/relabel.py` | EDF copy with renamed signals for a channel mapping |
| `inference/catalog.py` | `ModelCatalog`: which models exist right now |
| `inference/runner.py` | Starts the worker, checks and stores its results |
| `inference/worker.py` | Runs in its own process: loads the package, checks channels, predicts |
| `results/predictions.py` | `PredictionStore`; intervals, events and reduction as DataFrames, JSON records |
| `results/annotations.py` | Corrections as an append-only edit list (`AnnotationService`, internal name) |
| `results/exports.py` | JSON result export and workspace contents |
| `results/workspace.py` | Workspace format, safety checks, import |

To add an endpoint, add a route to the matching `api/` module and its models to
`api/schemas.py`; the logic belongs in the topic's module.

## What comes from sleepwalker, what is the API's own

The API is meant to be a thin layer between sleepwalker and a GUI. For completeness a short overview:

| Need | Sleepwalker provides |
| --- | --- |
| EDF metadata (signals, units, rates, start, duration) | `core.signal.read_edf_meta`, via `recording/study.py` |
| Signal samples for plots and REST | `core.signal.read_edf_native` |
| Describing a model package without loading it | the manifest written by `PackagedModel.save`; `FORMAT_VERSION` |
| Running a model on one EDF | `load_packaged_model` and `PackagedModel.predict_patient`, in the worker |
| Which EDF signal feeds which input | `dataset.select_channels`, in the worker |
| Prediction table (time, `prob__<class>`) | `deployment.predictions` output, stored as it is apart from the time conversion |

The API adds what sleepwalker has no counterpart for: sessions and their expiry,
background jobs, signal and prediction reduction for display, events merged from
intervals, the background-class guess, human corrections, the channel mapping chosen
by a user, and JSON/workspace export and import.

Deliberate choices worth knowing:

- Packages are loaded only in the worker, never in the API process: a package that
  fails or hangs while loading cannot take down the API, and a folder of many models
  costs nothing until one is used. The catalog therefore reads manifests only.
- The catalog trusts the manifest: sleepwalker validated the classification contract
  when it saved the package. Channel aliases come from `config.data.channels`, the
  training config stored with the package, not from a dedicated manifest field.
- A channel mapping is applied by relabeling a copy of the EDF (`recording/relabel.py`),
  because sleepwalker itself resolves names through per-cohort alias lists and has no
  per-recording mapping.

## Models

Models are not registered. `ModelCatalog` reads the subfolders of `--models` on
every lookup, so a newly added model is usable without a restart:

```text
models/
  sw-sleep/
    manifest.json   # read by the API
    model.pt        # only ever loaded by the worker
```

- A model's ID is `name` from its manifest. If several packages share a name, the
  one with the newest `manifest.json` wins.
- An invalid or half-copied package is skipped and logged once. To publish without
  a visible half-written state, copy to a temporary name and rename the folder last.
- A job fixes its packages when it starts. If a package is overwritten during the
  job, the job fails with a clear error and the next one uses the new package.
- The SHA-256 of the weights is stored as `version` in the session's provenance and
  in workspace exports, because the ID stays the same across retrainings.
- Multi-task packages (`joint`) are skipped until multi-task results are implemented.

The manifest fields used are `format_version` (equals sleepwalker's
`FORMAT_VERSION`), `classification.type` (only `single-head-multiclass`), `name`,
`task`, `classification.classes`, `input_channels`,
`config.data.channels[].physical_names` (accepted EDF channel names),
`classification.target_resolution / sequence_len` (output resolution) and `sha256`
(becomes `version`). Packages contain pickled Python objects: only install packages
you trust, and never accept them as uploads.

Model packages are not part of the repository (`models/` is in `.gitignore`), so a
fresh clone needs them copied into `models/`.

## Inference

`inference/runner.py` starts `inference/worker.py` as a separate process for each model,
using the server's own Python. The worker loads the package and calls its
`predict_patient`, so each package decides how it runs on a recording. The separate
process has two purposes:

- **Cancellation:** cancelling kills the worker's whole process group, including the
  framework's multiprocessing children.
- **Memory:** all model memory is released when the worker exits.

Request and result travel as JSON and CSV through a private temporary directory
that is removed even after a forced kill. Each model's result is published as soon
as it is done. If a model fails, the others still run; the job then fails with the
first error and lists all failed models in `details.failed_models`, so a client can
start just those again. Every model run becomes its own prediction with an ID
(`pred_<uuid>`) and `model`: the model's ID, name, task, classes, `version` (SHA-256 of
the weights) and any channel map. Several models of one task, or the same model twice
(e.g. with another channel map), stand side by side. Inference jobs run one at a time in order of arrival, in a queue of their
own (`app.state.inference_queue`); the others stay `queued` and hold no thread the API
needs for other requests. Cancelling a queued job takes effect when it is its turn. The
worker's traceback goes to the server log, never to clients.

### Channel mapping

A model finds its inputs by the EDF signal names its package accepts (`GET /models`
lists them as `channel_aliases`), matched exactly like sleepwalker does, including
case. The inference worker checks this with sleepwalker's own `select_channels`
after loading the package: a model without its signals fails with
`MISSING_REQUIRED_CHANNEL` (`details.reason` names the input), the other models of
the job still run. If a recording names a signal differently, the
client can assign it: `"channel_map": {"<model id>": {"<input>": "<signal id>", ...}}`
must cover every input of that model, and one signal can feed only one input per
model. The worker then gets a copy of the EDF in the session folder in which only
the header labels differ: the chosen signal carries the input's first package name,
and other signals that would also match are renamed `unused N`. The mapping is
stored with the model's provenance and exported with the workspace. Different
derivations are a clinical decision; the API only applies what the client chose.

## Time and intervals

- **Time** is a float in seconds since the recording start (`recording_start` in
  `GET /sessions/{id}`). In `/docs` it appears as type `number`.
- **Every prediction is an interval** `[start, end)`: `start` inclusive, `end`
  exclusive, length = the task's `resolution`. A record looks like
  `{"start": 30.0, "end": 60.0, "label": "n1", "probabilities": {"wake": 0.2, "n1": 0.8}}`;
  `label` is the most likely class.
- **A window** `start`/`end` in `GET .../predictions/{prediction_id}` returns every interval that
  overlaps it, including intervals cut by its edges. `GET .../predictions?time=t`
  returns, per prediction ID, the interval with `start <= t < end`, or `null`.
- **`max_points`** (2–100,000, default 2000) caps `predictions`. Beyond it, consecutive
  intervals are merged into equal groups that keep each class's highest probability,
  so short peaks stay visible; `downsampled` is then true. Merging never spans a gap
  without predictions. `events` and `corrected` are never reduced.
- **Kinds:** `epoch` tasks (sleep stages) label every interval. `event` tasks have one
  background class ("nothing happens"); consecutive intervals of the same other class
  form an **event** with an `id` and the mean `probabilities`. A manifest cannot
  declare the kind yet, so `background_class` guesses it from the class names
  (`no_arousal`, `no desaturation`, `regular breathing` …). With today's packages,
  `sleep` is `epoch` and `arousal`, `breathing` and `desaturation` are `event`.
- **`corrected=true`** adds `corrected`: the model output with all active corrections
  applied (see [Corrections](#corrections)).

Internally (`results/predictions.py`) all of this stays a DataFrame with `start`,
`end`, `label` and `prob__<class>` columns, the column layout of sleepwalker's
prediction tables, and becomes JSON records only for the response.

## Jobs

Inference, export and import run in the background as jobs:
`queued -> running -> succeeded | failed`, and `cancelling -> cancelled`. A session
has at most one active job and does not expire while it runs. A failed job still
answers `200` on `GET /jobs/{id}`, with the reason in `error`.

`GET /jobs/{id}/events` sends named `job_update` events, ending with the final state,
and a `: keep-alive` comment every 15 seconds. Slow clients may miss intermediate
updates but never the final state. If the job is deleted, the stream sends
`job_deleted`. Disconnecting does not cancel the job. There is no replay: a
reconnecting client starts at the current state.

## Corrections

Corrections never change model output; they are appended as edits.
`GET .../corrections` returns `edits` (full history), `labels` (the latest active
`set_label` per task and start), `events` (active human events) and `deleted_events`.

Corrections belong to a task, not to one prediction: the request names the `task`,
and a correction shows up in every prediction of that task. Only `delete_event` of a
model event hits one prediction, because the event ID `model:<prediction_id>:<ms>`
names it.

- `set_label` applies to `epoch` tasks. `start` must be the start of an existing
  prediction interval of the task, within 1 µs. It is not a multiple of the resolution: a
  desaturation interval `[35, 45]` is corrected with `start: 35`.
- `add_event` and `delete_event` apply to `event` tasks.
- `revert` undoes any edit except another `revert`.

`GET .../predictions/{prediction_id}?corrected=true` and the JSON export (with `corrections`)
also return `corrected`: the model output with all active edits applied. For `epoch`
tasks one entry per epoch, for `event` tasks the remaining model events plus human
events. Each entry is an interval record with `source` (`model` or `human`); human
entries have no `probabilities`.

Internally, corrections are still called annotations (`results/annotations.py`,
`AnnotationService`, and `annotations/edits.json` in the workspace archive).

## Signals

`/signals/{signal}` reads the range with sleepwalker in chunks of 2^20 samples and
returns the first and last sample plus the strongest value per bucket. `max_points`
is 2–100,000. Memory stays bounded, but a whole night still takes disk and CPU time.

The browser UI does not use it for its plots: it keeps a local copy of the EDF and
resamples it itself (`ui/figures.py`), so the server holds no plot state.

## Exports and workspaces

`POST .../exports` accepts two modes:

- `{"mode": "results", "include": {...}}` writes a JSON result document.
  `include` selects `predictions`, `probabilities`, `corrections` and `metadata`.
  Each entry of `predictions` carries its `id` and `model`; `metadata` also adds
  `models`, the same `model` entries as a list.
- `{"mode": "workspace"}` writes `<id>.sleepwalker.zip`,
  which `POST /sessions/import` can restore:

```text
manifest.json           format version, file lists (predictions by ID), SHA-256 of all files
study/source/<file>     the original study files
predictions/0000.json   one document per prediction, with its ID and model
annotations/edits.json  all correction edits in order
```

Archives contain only data and are never executed. Checksums detect corruption but
do not prove authenticity. The upload is checked for unsafe paths, size limits
(10 GiB total, 256 MiB per JSON document, 10,000 files) and the format version. The
import job then verifies checksums, reads the study from the restored EDF, replays
the edits through the same rules as the API and assigns new IDs to edits and events. A failed import leaves a `failed` session.

## Sessions and storage

A session's deadline moves forward on every access and when a job finishes. A
background task deletes expired sessions every 60 seconds. Files live under
`<tmp>/sleepwalker`; a lock file prevents two servers from sharing that directory,
and on startup leftover session folders from an earlier run are removed.

## Tests

```bash
python -m pytest tests/server ui/tests/test_*.py

# UI modules; on the cluster with the Node.js that ships with Playwright
NODE=$(python -c "import os, playwright; print(os.path.join(os.path.dirname(playwright.__file__), 'driver', 'node'))")
for test in ui/tests/test_*.mjs; do "$NODE" "$test"; done

# Also runs the real models on synthetic EDFs:
python -m pytest tests/server/test_real_models.py --inference-models src/sleepwalker/server/models
```

`tests/server/` holds all API tests, one file per topic (sessions, jobs, inference,
predictions, corrections, exports); the rest of `tests/` belongs to the framework.
The real-model run checks technical compatibility, not predictive quality.

## Open points

What is not done yet, roughly in order of importance for running this with patient data.

- **TLS.** The API speaks plain HTTP on `127.0.0.1`. In operation a reverse proxy
  (Caddy, nginx) terminates TLS in front of it, optionally with client certificates
  per machine (mTLS). The proxy needs a body limit of about 10 GB for uploads,
  `proxy_buffering off` for `/api/v1/jobs/*/events`, and long timeouts.
- **Authentication and ownership.** Today the session ID is the only secret: whoever
  knows it can read the session, and whoever knows a job or export ID can reach its
  data. Plan: a `CurrentUser` dependency (identity from the proxy's client certificate
  or a token/OIDC login, to be decided with the hospital IT), an `owner` on `Session`
  set on upload and import, the check in `require_session` (`api/deps.py`), and the
  same check in `/jobs/{id}*` and `/exports/{id}*` via `job.session_id` and
  `export.session_id`, which do not go through `require_session`.
- **One process.** Sessions, jobs and predictions live in memory, so uvicorn must run
  with a single worker. The GPU is the bottleneck anyway.
- **Storage and docs.** The server has no `--storage` option; files go to
  `<tmp>/sleepwalker`. For patient data use a dedicated directory with mode 0700 on
  an encrypted volume. Turn off `/docs` in operation.
- **Memory of the API process.** The API imports torch (about 400 MB) only because
  `inference/catalog.py` takes `FORMAT_VERSION` from `sleepwalker.deployment.package`.
- **Comparing models.** Predictions of several models of a task appear as separate
  UI tracks. A row marking epochs where they disagree is a possible follow-up.
- **UI.** `starlette.middleware.wsgi` is deprecated
  and should be replaced by `a2wsgi`. The browser test app (`ui/tests/browser_app.py`)
  reaches the API in the same process, so job events arrive only at the end there.
