from datetime import datetime
import time

import pandas as pd
from torch.utils.data import DataLoader
from sleepwalker.datasets.Basedataset import batch_collate

from sleepwalker.utils import logger

def iterate_dataset(dataset, num_batches, batch_size = 128, preprocessors = None, device="cuda"):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn= lambda x: batch_collate(x, ignore_list=["time", "patient", "target", "target_extra"]))

    cnt = 0
    assert len(loader) > 0

    logger.progress_start(total=min(num_batches, len(loader)), desc="Testing batches")
    for batch in loader:
        if batch is None:
            continue
        assert "data" in batch

        if preprocessors:
            x = batch["data"].to(device)
            for pre in preprocessors:
                pre.update(x)
                x = pre(x)

        assert "patient" in batch
        assert "time" in batch
        assert "target" in batch

        if dataset.has_extra_target():
            assert "target_extra" in batch

        cnt += 1
        logger.progress_advance(1)
        if cnt >= num_batches:
            break
            
    logger.progress_close()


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
