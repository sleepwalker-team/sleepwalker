"""Explicit test-only UI server with deterministic model results, never production."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2 as httpx
import numpy as np
import pandas as pd
import uvicorn

from sleepwalker.server.app import create_app
from sleepwalker.server.inference.catalog import ModelInfo, ModelCatalog
from sleepwalker.server.core.storage import TemporaryStorage
from sleepwalker.server.core.jobs import JobPhase
from sleepwalker.server.inference.runner import model_provenance
from sleepwalker.server.results.predictions import PredictionKind, PredictionResult, PredictionStore

from ui.app import create_ui_app


class TestRunner:
    def __init__(self, store):
        self.store = store

    def run(self, session, models, report_progress, check_cancelled, channel_map=None):
        results = []
        for model in models:
            check_cancelled()
            report_progress(JobPhase.INFERENCE, None, "Deterministic GUI test predictions")
            if model.task == "arousal":
                # Arousals at 15, 65 and 110 s; the later two with changing probability.
                times = np.arange(.5, session.edf["duration_s"], 1.)
                inside = lambda start: (times > start) & (times < start + 5)
                p = np.select([inside(15), inside(65) | inside(110)], [1., .5 + .1 * (times % 5)], .05)
                frame = pd.DataFrame({"time": times, "prob__arousal": p, "prob__no_arousal": 1 - p})
            elif model.task == "desaturation":
                times = np.arange(model.output_resolution / 2, session.edf["duration_s"], model.output_resolution)
                p = .3 + .2 * np.sin(times / 20)
                frame = pd.DataFrame({"time": times, "prob__desaturation": p, "prob__no desaturation": 1 - p})
            else:
                times = np.arange(model.output_resolution / 2, session.edf["duration_s"], model.output_resolution)
                winner = "n2" if "n2" in model.classes else model.classes[0]
                values = {f"prob__{label}": np.full(len(times), 1 - .04 * (len(model.classes) - 1) if label == winner else .04) for label in model.classes}
                frame = pd.DataFrame({"time": times, **values})
            results.append(PredictionResult(session_id=session.id, model_id=model.id, task=model.task, classes=model.classes, resolution=model.output_resolution, frame=frame, kind=model.output_kind, model=model_provenance(model, (channel_map or {}).get(model.id))))
        check_cancelled()
        for result in results:
            self.store.add(result)


def test_api(root):
    specs = [("sleep", ("wake", "n1", "n2", "n3", "rem"), 30, PredictionKind.EPOCH), ("arousal", ("arousal", "no_arousal"), 1, PredictionKind.EVENT), ("desaturation", ("desaturation", "no desaturation"), 1, PredictionKind.EVENT)]
    models = [ModelInfo(id=f"test-{task}", name=f"TEST · {task}", task=task, classes=classes, input_channels=("EEG",), output_resolution=resolution, package_path=Path("test-only"), output_kind=kind) for task, classes, resolution, kind in specs]
    models.append(ModelInfo(id="test-unmatched", name="TEST · unmatched inputs", task="unmatched", classes=("artifact",), input_channels=("C3-M2", "E1-M2", "Chin EMG", "ECG"), output_resolution=1, package_path=Path("test-only")))
    store = PredictionStore()
    return create_app(model_catalog=ModelCatalog(models=models), prediction_store=store, inference_runner=TestRunner(store), temporary_storage=TemporaryStorage(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=6019)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="sleepwalker-ui-browser-") as directory:
        api = httpx.AsyncClient(transport=httpx.ASGITransport(app=test_api(Path(directory) / "api")), base_url="http://api")
        uvicorn.run(create_ui_app(api, TemporaryStorage(Path(directory) / "ui")), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
