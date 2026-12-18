from datetime import datetime
import time

import pandas as pd


def edf_meta(signals=("EEG",), *, duration=60.0, start=datetime(2025, 1, 1), unit="uV", sample_rate=200.0, patient=None) -> dict:
    """Session metadata as recording.study.read_study returns it."""
    start = pd.Timestamp(start)
    return {"start": start, "end": start + pd.to_timedelta(duration, unit="s"), "duration_s": duration, "signals": list(signals), "fs": {signal: float(sample_rate) for signal in signals}, "units": {signal: unit for signal in signals}, "source": "pyedflib", "patient": patient or {}}


def wait_for_job(client, job_id, timeout=120.0) -> dict:
    """Inference runs in the app's own queue thread, so a test waits until the job has ended."""
    deadline = time.monotonic() + timeout
    while (job := client.get(f"/api/v1/jobs/{job_id}").json())["state"] not in {"succeeded", "failed", "cancelled"}:
        assert time.monotonic() < deadline, job
        time.sleep(0.01)
    return job
