# Sleepwalker UI

A lightweight browser interface for EDF recordings. Connect to a server, open a session, run models, review signals and predictions, correct predictions, and export the results.

All UI code lives in `ui/`. For API documentation, see [`sleepwalker/server/`](../src/sleepwalker/server/README.md).

## Getting started

The UI runs on the user's computer. The API and inference workloads run on the server.
The UI reads and resamples signals from a local copy of the EDF file, so zooming and panning require no network connection. It forwards all other requests (`/api/...`, `/health`, `/docs`) to the API unchanged.

Run the following commands from the repository root (the directory containing `pyproject.toml`) using Python 3.10 or later.

**Server (GPU machine)**

See [`sleepwalker/server/`](../src/sleepwalker/server/README.md).

```bash
python -m pip install -e . -r src/sleepwalker/server/requirements.txt
python -m sleepwalker.server --models src/sleepwalker/server/models --device cuda
```

With `--device cuda`, the server exits at startup unless it can see a GPU. Check with `nvidia-smi`. If no GPU is available, use `--device cpu`.

**Clinician's workstation**

The UI requires only `mne`, `pyedflib`, and `scipy` from the framework. It runs without PyTorch or the other training dependencies. To keep the environment lightweight and avoid the high memory usage of the Conda solver, use a virtual environment.

```bash
python3 -m venv ~/.venvs/sleepwalker-ui
source ~/.venvs/sleepwalker-ui/bin/activate
pip install --no-cache-dir -e . --no-deps
pip install --no-cache-dir -r ui/requirements.txt mne scipy "pandas>=2.2,<3"

python -m ui --api http://127.0.0.1:6006
```

Open <http://localhost:6007/ui/> in your browser. Use `--api` to set the API address, `--port` to set the UI port (default `6007`), and `--storage` to set the directory for local EDF copies (default `<tmp>/sleepwalker-ui`).

When you open an EDF file, the UI keeps a copy in `--storage/<session id>` and uploads the file to the API. When you import a workspace, the UI forwards the archive and extracts only the EDF file locally. The UI deletes the local copy when you delete the session in the UI, after two hours without plot access, or when the UI shuts down. It rejects invalid EDF files locally before upload.

### Running the UI locally and the API on a cluster

To test over a real network, before TLS is configured for the API, use an SSH tunnel.

```bash
# locally, Terminal 1: Tunnel to the API (via VPN or with -J <gateway>)
ssh -N -L 6006:127.0.0.1:6006 <cluster>
curl http://127.0.0.1:6006/health          # should return {"status":"ok"}

# locally, Terminal 2
python -m ui --port 6017                   # Browser: http://localhost:6017/ui/
```

**Troubleshooting**

- **`API_UNAVAILABLE`** reports the address and the cause. If only `localhost:6006` responds and `127.0.0.1:6006` does not (IPv6-only forwarding), start the UI with `--api http://localhost:6006`. If VS Code forwards the port, use the local port shown in the Ports tab in your `--api` URL. If `http_proxy` is set, start the UI with `NO_PROXY=localhost,127.0.0.1`.
- **Port in use** (`address already in use`) — Choose a different port with `--port`.
- **`Model inference failed`** comes from the server. Check the server log for the traceback.
- **404 on `/` or `/ui/` at `:6006`** — Only the API runs on this port. Open the interface on the UI port.

## Using the UI

| Start page | Viewer |
| --- | --- |
| ![Start page with server and model selection](screenshots/entry.png) | ![Viewer with two runs of the sleep model, a corrected epoch and two event tasks](screenshots/viewer.png) |
| **Correction dialog** | **Channel mapping** |
| ![Correcting one sleep epoch](screenshots/correction.png) | ![Second run of the sleep model with EEG mapped to EOG by hand](screenshots/channel-mapping.png) |

The screenshots show the browser test instance (`python -m ui.tests.browser_app`) with its deterministic test models.

- At startup, the UI checks the current instance. Enter additional server addresses in the server form. Only these server profiles are saved persistently in the browser.
- Select an EDF file and choose whether to open it without inference or run inference after upload. You can select several models of the same task. In the viewer, use **Models…** to run more models, or the same model again, for example with another channel mapping. Each model run gets its own track, named after the task and the model, with (2), (3) … for repeated runs. Existing tracks are never overwritten.
- The model selector lists the required inputs. The UI uses the same naming rules as the server, based on `channel_aliases` from `GET /models`. If it cannot match all inputs for a selected model, the **Channel mapping** dialog opens before inference starts. To run a model with another mapping, for example a second time with a different EEG derivation, check **Map channels by hand** in **Models…**; the dialog then always opens, with the automatic matches preset.

  Model inputs appear on the left and EDF channels on the right. Lines in each model's color connect matching pairs. Solid lines indicate automatic matches and dashed lines indicate manual connections. The UI suggests matches for names that differ only in case or spacing. It sends these suggestions to the API as `channel_map`, just like manual connections.

  To connect a pair, click the input and then the channel, or drag between them. Click a line or × to remove the connection. Select **Do not run** to exclude a model. You can start inference once every active model has all its inputs connected. Each EDF channel can supply at most one input per model.

  The UI sends a `channel_map` for each model with manual connections. Other models use the server's mapping. A qualified clinician must review any differences in signal derivations. Sleepwalker's inference worker checks whether the channels match. If a signal is missing, only the affected model fails. The other models continue, and the error message identifies the missing input. Changing which channels appear in the plot has no effect on model inputs.
- Use **Channels…** to select and reorder channels. The existing resampler loads only the selected channels.
- Drag in the signal plot to select an interval. **Select** is the default mouse tool. Switch to **Pan** to move along the time axis. Use the mouse wheel to zoom. The tracks below share the same time range. Navigation affects only the time axis. Amplitude axes stay locked while you drag or zoom. Use the left and right arrow keys to shift the visible window. Each channel's time axis runs from zero to the end of the recording. Zooming out stops at the full recording, and panning to either edge preserves the window width. The UI resets these limits when you change the EDF file or the visible channels.
- Click a class segment to select it and display an outline. You can also drag directly in a prediction track to select an interval. Right-click the selection to open the correction and editing menu, or choose **Edit selection…** to open the dialog. As elsewhere in the UI, start and end times show elapsed time since the recording began (`HH:MM:SS`, with a decimal point for fractional seconds). When the timeline has focus, press **Shift+F10** to open the context menu. Click a track name to expand its individual class tracks. Use the up and down arrow keys on the focused timeline or the details panel to select a track.
- Predictions follow the API's `kind` and `resolution` fields. Sleep staging uses epochs. Arousal, respiration, and desaturation use events. Gaps indicate missing predictions and carry no negative class label.
- Tracks use thin gray baselines in place of background bars. Active classes appear as solid, flat segments. W is yellow, N1 light blue, N2 blue, N3 purple, REM magenta, arousal orange, apnea red, and desaturation turquoise. Negative classes have no color fill. Class names and a compact legend supplement the colors. Reordering tasks preserves the colors.
- In the dialog, set the task, start time, end time, and class, then select **Save**. For epoch-based tasks, corrections apply to every complete epoch that overlaps the selection. The dialog shows the actual epoch boundaries and count before you save. For event-based tasks, you define the boundaries of manually annotated events. Corrections belong to the task, so they appear on every track of that task.

  A small **M** marks corrected classes in the track. A black outline indicates the current selection. The outline is dashed for intervals. The details panel still shows the original model prediction and its probabilities. The former correction form in the right panel has been removed.
- Click your edits directly and use the context menu to edit or delete them. Deleting a class correction reverses that specific change, revealing any earlier correction for the same epoch. The history still supports **Undo**. When you edit an event, the UI saves the replacement first and then deletes the old event. If deletion fails, it rolls back the replacement. The UI saves multiple epochs through separate calls to the existing API. If some calls fail, the dialog stays open and reports how many epochs were saved. The context menu for a selected interval also lets you undo multiple class corrections within it at once. This action deletes manually added events only if they fall entirely within the selection.
- Use **Delete event** (`delete_event`) to hide a model-generated event on its own track only. Its boundaries cannot be changed. **Delete prediction** is disabled and explains this restriction. Corrections are stored separately, leaving the original model results intact. The API has no general redo operation.
- **Export** creates a JSON file with the components you select or a complete `.sleepwalker.zip` workspace containing the EDF file, results, metadata, and history. You can reopen a workspace from the start page. Downloads come directly from the export endpoint, so the browser does not need to load large files into a Blob.
- **Close…** lets you save, keep the temporary session, or explicitly delete it. **Return to start page and keep session** leaves the viewer and keeps the recording on the server.
- **F5** automatically reopens the same session. The URL includes the session ID as `/ui/?session=…`. You can open this link in another tab. The UI restores the time window, channel selection, time cursor position, selected task, expanded tracks, and mouse tool. It reconnects to known running jobs and imports a legacy session reference from the previous GUI on first load.
- The start page shows up to 20 **recent sessions opened in this browser** at the same server address. The UI checks their current status through the existing session endpoints. **Resume** opens an available session. **Remove from list** removes only the browser entry. If you deliberately leave the viewer, reloading keeps you on the start page. The UI identifies expired and deleted sessions. A temporary connection failure leaves the references intact and lets you retry.
- The browser stores the shared list and its view metadata in `localStorage`. Each tab also stores its current session and view in `sessionStorage`. These stores contain the filename, session and job IDs, and UI selections. They contain no EDF data, signal arrays, or prediction arrays. The list covers only sessions known to the browser because the current API has no endpoint for listing all sessions on the server. Sessions are temporary and remain available only as long as the server retains them.

## Integration

`app.py` combines the static UI, a Dash signal plot at `/ui/plot/`, and a proxy that forwards all other paths to the API in a single Starlette application. It handles only `POST /api/v1/sessions`, `POST /api/v1/sessions/import`, and `DELETE /api/v1/sessions/{id}` specially to create or delete the local EDF copy. The API request and response remain unchanged.
`PlotlyService` in `figures.py` manages the Plotly Resampler figures for these copies.

The UI uses small local ES modules and requires no build step, external fonts, or CDN dependencies. The signal plot is an embedded Dash graph. A same-origin messaging channel carries the time range, selection, and plot status. For signal data, `plots.py` calls only `PlotlyService` from `figures.py`. Uploads use direct multipart transfers. All domain operations use existing API endpoints. Job status updates arrive via server-sent events (SSE), with polling as a fallback if the stream fails.

Each page load creates a unique `view_id`. The UI explicitly releases plot state when you leave the page and also removes it after three minutes of inactivity. A visible tab renews its plot access every 45 seconds. When you return to a tab that has been hidden long enough for its view to expire, the UI recreates the view. The existing session TTL and the API's deletion rules govern how long the study remains available. Closing a tab does not guarantee immediate session deletion.

Run **one web process** per instance. Web workers and replicas do not share the existing in-memory stores.

The resampler loads each selected channel in full into the UI process's RAM. The browser receives approximately 2,000 points per visible window width, subject to a per-channel limit. Set this limit under **Settings** in the header (10,000 to 100,000 points, default 25,000). The browser remembers your choice. The remaining points provide a buffer on either side of the visible window. At 25,000 points, the buffer spans five window widths on each side. At 100,000, it spans 24 on each side. Changing the limit rebuilds the figure. The UI can pan without another resampler request as long as the visible window stays within the loaded range and its width remains at least half the original width.

Zooming uses resampler patches without reloading the EDF file. Resampler requests include the time range of every subplot so that even the lower channels receive the original samples at high zoom levels. The plot height tracks the iframe height directly and stays stable during responsive Dash updates. The UI batches rapid navigation actions over 80 ms. Stale status responses cannot reset the visible time range. The time cursor is a separate DOM marker, so moving it does not rebuild the plot.

The UI queries the existing prediction endpoints for the visible time range. The initial signal view supports sessions with a single EDF file, in line with the existing adapter.

## Tests

```bash
python -m pip install pytest
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest ui/tests/test_*.py -q
```

You can also test the JavaScript logic with Node.js. The cluster has no system Node.js, but Playwright ships one:

```bash
NODE=$(python -c "import os, playwright; print(os.path.join(os.path.dirname(playwright.__file__), 'driver', 'node'))")
for test in ui/tests/test_*.mjs; do "$NODE" "$test"; done
```

The integration tests cover API forwarding, real EDF uploads and workspace imports with local copies, resampling during zoom, tab isolation, channel changes, rejection of stale commands, and cleanup of inactive views.

To run the tests in a real browser, use the following commands.

```bash
python -m pip install playwright
python -m playwright install chromium
python -m ui.tests.browser_app --port 6019
# In a second terminal:
python -m ui.tests.browser_check --url http://localhost:6019
python -m ui.tests.browser_plot_check --url http://localhost:6019
python -m ui.tests.browser_bounds_check --url http://localhost:6019
python -m ui.tests.browser_corrections_check --url http://localhost:6019
python -m ui.tests.browser_sessions_check --url http://localhost:6019
```

On the cluster, Chromium lacks a few system libraries. Without root, unpack them into any directory and put it on `LD_LIBRARY_PATH`:

```bash
mkdir -p ~/chromium-libs && cd ~/chromium-libs
apt-get download libnss3 libnspr4 libgbm1 libdrm2 libwayland-server0 libxcb-randr0
for deb in *.deb; do dpkg -x "$deb" .; done
export LD_LIBRARY_PATH=~/chromium-libs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

The browser test instance uses only the EDF test file and explicitly configured deterministic test models. These models exercise GUI workflows and have no medical purpose. The UI starts without test models during normal use.

The integration uses [Dash clientside callbacks](https://dash.plotly.com/clientside-callbacks) and [plotly-resampler](https://github.com/predict-idlab/plotly-resampler).

**Test status (December 2026)**

The Python and JavaScript tests in `ui/tests/` pass, and so do all browser checks except `browser_bounds_check`: after "Go to 00:09:30" the plot does end at 690 s, but its `wait_for_function` times out; the cause is still open.

### Signal navigation

The browser moves the existing signal traces immediately during navigation. Plotly updates run sequentially. The UI sends the visible time range for resampling only after movement ends. Mouse wheel and pinch gestures zoom around the pointer without inertia. Horizontal trackpad gestures pan the view. A fast drag produces a brief glide of up to 65 pixels. The time axis and traces remain undistorted at the recording boundaries. A subtle edge indicator aligns precisely with the plotting area and fades out about 160 ms after release. New gestures interrupt any animation in progress.

Interval selection still uses Plotly's precise native selection tool. The `prefers-reduced-motion` setting disables edge animations and inertial panning.

`python -m ui.tests.browser_motion_check` checks that the plot moves before release, the window width stays constant, the edge indicator is pixel-aligned, zooming stops immediately, and reduced motion works. The browser tests for recording boundaries, rapid navigation with delayed responses, and corrections are also relevant.

### Language

The language selector in the header switches the UI between German and English. The browser stores the preference under `sleepwalker.language`. Switching languages requires no reload and preserves the session, time window, channel selection, highlighted interval, and model selection. Translations also cover dialogs, status messages, class labels, canvas tracks, and labels for assistive technologies. EDF channel names, model names, and API identifiers remain unchanged. Buttons omit ellipses, and the UI still explicitly indicates when loading is in progress.

The translations live in `ui/assets/i18n.js`. Static HTML text and attributes use `data-i18n`. Dynamic text uses `t`.

`node --test ui/tests/test_i18n.mjs` checks language selection, persistence, placeholders, and multipart messages. `python -m ui.tests.browser_language_check` checks language switching, preservation of selections and the session, corrections in English with unchanged API identifiers, and session restoration after pressing F5.

### Theme

The sun/moon toggle in the header switches between light and dark mode. The browser stores the preference under `sleepwalker.theme`. Switching themes preserves the session, time window, and selection and requires no server restart. CSS variables control the appearance of controls and canvas tracks. The Plotly bridge updates the background, signal color, grid, and labels locally. Class colors stay the same in both themes. Selection outlines are light in dark mode.

`python -m ui.tests.browser_theme_check` checks the icon and language, session restoration, Plotly colors, preservation of data and time ranges, selections, corrections, and compact windows.

