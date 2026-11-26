from sleepwalker.server.results.exports import ExportService
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from sleepwalker.server.results.annotations import AnnotationService
from sleepwalker.server.results.exports import ResultExportOptions
from sleepwalker.server.results.predictions import PredictionKind, PredictionResult, PredictionStore
from sleepwalker.server.core.sessions import Session, SessionState
from tests.utils import edf_meta


def _session() -> Session:
    created_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return Session(
        id="sess-test",
        created_at=created_at,
        expires_at=created_at + timedelta(hours=2),
        last_accessed_at=created_at,
        source_files=[Path("record.edf")],
        state=SessionState.READY,
        edf=edf_meta(duration=60.0),
    )


def test_builds_portable_result_payload_with_predictions_and_annotations() -> None:
    prediction_store = PredictionStore()
    prediction_store.add(
        PredictionResult(
            session_id="sess-test",
            model_id="sleep-model",
            task="sleep_stage",
            classes=("wake", "n1"),
            resolution=30.0,
            frame=pd.DataFrame(
                {
                    "time": [15.0],
                    "prob__wake": [0.8],
                    "prob__n1": [0.2],
                }
            ),
        )
    )
    annotation_service = AnnotationService()
    edit = annotation_service.set_label("sess-test", "sleep_stage", 0.0, "n1")
    service = ExportService(
        None,
        prediction_store,
        annotation_service,
        clock=lambda: datetime(2025, 1, 2, 12, 0, tzinfo=timezone.utc),
    )

    payload = service.build_payload(_session())

    assert payload["format"] == "sleepwalker-results"
    assert payload["version"] == 1
    assert payload["exported_at"] == "2025-01-02T12:00:00Z"
    assert payload["session"] == {
        "id": "sess-test",
        "created_at": "2025-01-01T00:00:00Z",
        "expires_at": "2025-01-01T02:00:00Z",
        "duration": 60.0,
        "recording_start": "2025-01-01T00:00:00",
        "patient": {},
        "signals": [
            {"id": "EEG", "label": "EEG", "unit": "uV", "sample_rate": 200.0}
        ],
    }
    assert payload["tasks"] == [
        {
            "model_id": "sleep-model",
            "task": "sleep_stage",
            "kind": "epoch",
            "classes": ["wake", "n1"],
            "resolution": 30.0,
            "predictions": [
                {
                    "start": 0.0,
                    "end": 30.0,
                    "label": "wake",
                    "probabilities": {"wake": 0.8, "n1": 0.2},
                }
            ],
            "effective": [{"start": 0.0, "end": 30.0, "label": "n1", "source": "human"}],
        }
    ]
    assert payload["annotations"] == [
        {
            "id": edit.id,
            "session_id": "sess-test",
            "operation": "set_label",
            "created_at": edit.created_at.isoformat().replace("+00:00", "Z"),
            "task": "sleep_stage",
            "start": 0.0,
            "label": "n1",
        }
    ]


def test_can_omit_probabilities_and_exports_hard_labels() -> None:
    prediction_store = PredictionStore()
    prediction_store.add(
        PredictionResult(
            session_id="sess-test",
            model_id="arousal-model",
            task="arousal",
            classes=("no_arousal", "arousal"),
            resolution=30.0,
            frame=pd.DataFrame(
                {
                    "time": [15.0],
                    "prob__no_arousal": [0.1],
                    "prob__arousal": [0.9],
                }
            ),
            kind=PredictionKind.EPOCH,
        )
    )
    service = ExportService(None, prediction_store, AnnotationService())

    payload = service.build_payload(
        _session(),
        ResultExportOptions(probabilities=False),
    )

    assert payload["tasks"][0]["predictions"] == [{"start": 0.0, "end": 30.0, "label": "arousal"}]
    assert payload["tasks"][0]["effective"] == [{"start": 0.0, "end": 30.0, "label": "arousal", "source": "model"}]


def test_can_exclude_optional_result_sections() -> None:
    service = ExportService(None, PredictionStore(), AnnotationService())

    payload = service.build_payload(
        _session(),
        ResultExportOptions(predictions=False, annotations=False, metadata=False),
    )

    assert set(payload) == {"format", "version", "exported_at"}
