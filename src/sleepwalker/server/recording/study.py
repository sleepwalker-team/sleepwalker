"""Check an uploaded study and read its metadata with sleepwalker."""

from datetime import datetime
from pathlib import Path

import pyedflib

from sleepwalker.core.signal import read_edf_meta


class InvalidStudyError(Exception):
    pass


def read_study(files: list[Path]) -> dict:
    """Return sleepwalker's EDF metadata plus "patient"; only a single EDF is supported."""
    if len(files) != 1 or files[0].suffix.lower() not in {".edf", ".bdf"}:
        raise InvalidStudyError("Upload exactly one EDF file; export other formats such as Nox studies as EDF first.")
    try:
        # An open reader: no silent MNE fallback, since signals are read with pyedflib later.
        with pyedflib.EdfReader(str(files[0])) as reader:
            meta = read_edf_meta(reader)
    except Exception as exc:
        raise InvalidStudyError("File is not a valid or readable EDF file.") from exc
    if not meta["signals"] or meta["duration_s"] <= 0 or not all(meta["signals"]) or any(rate <= 0 for rate in meta["fs"].values()):
        raise InvalidStudyError("EDF file has no signals, an unlabeled signal, or an invalid duration or sampling frequency.")
    return {**meta, "patient": read_patient(files[0], meta["start"])}


def read_patient(path: Path, recording_start: datetime) -> dict:
    """Read sex and age from the EDF+ patient field ("code sex birthdate name"); "X" means unknown.

    The raw field is used because pyedflib already interprets the sex code.
    """
    with path.open("rb") as file:
        header = file.read(256)
    if header[192:196] not in (b"EDF+", b"BDF+"):
        return {}
    fields = header[8:88].decode("ascii", "replace").split() + ["X", "X"]
    patient = {"sex": fields[1]} if fields[1] != "X" else {}
    try:
        birth = datetime.strptime(fields[2], "%d-%b-%Y")
    except ValueError:
        return patient
    patient["age"] = recording_start.year - birth.year - ((recording_start.month, recording_start.day) < (birth.month, birth.day))
    return patient
