"""SHHS dataset adapter for NSRR and Profusion XML sidecars."""

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from sleepwalker.datasets.Basedataset import BaseDataset
from sleepwalker.datasets.utils import NSRR_EVENT_LABELS, read_nsrr, read_profusion


def correct_shhs_waveform(values: np.ndarray, *, unit: str | None, is_recording: bool) -> tuple[np.ndarray, str]:
    """Use relative units for SHHS respiratory inputs with missing dimensions.

    SHHS equipment documentation distinguishes older respiratory inputs from
    newer airflow on an auxiliary input with 250 microvolt sensitivity:
    https://sleepdata.org/datasets/shhs/pages/08-equipment-shhs1.md
    https://sleepdata.org/forum/shhs-database-new-air-signal
    Local October 2026 inspection found blank-unit AIRFLOW, ABDO RES and THOR
    RES with dummy +/-1 physical ranges. EDF FAQ Q8 permits such uncalibrated
    thermocouple exports: https://www.edfplus.info/specs/edffaq.html
    This recipe declares their scale relative; it does not infer a voltage gain
    or divide by 250. Already labelled signals and digital counts are retained.
    Apply this function only to the respiratory channels named above.
    """
    return values, "relative" if unit is None else unit


def correct_shhs_saturation(values: np.ndarray, *, unit: str | None, is_recording: bool) -> tuple[np.ndarray, str]:
    """Declare missing SHHS SaO2/SpO2 dimensions as percent.

    Local October 2026 inspection found blank dimensions with a 0..100 physical
    mapping. SHHS describes pulse oximetry here:
    https://sleepdata.org/datasets/shhs/pages/08-equipment-shhs1.md
    This is an explicit dataset recipe assumption. It preserves decoded values,
    gain, offset, labelled variants and digital counts. It does not check ranges.
    """
    return values, "%" if unit is None else unit


def get_preprocessors(channel_name: str) -> list[Callable[..., Any]]:
    """Return explicit unit-label corrections for one SHHS source channel."""
    if channel_name.upper() in {"AIRFLOW", "ABDO RES", "THOR RES"}:
        return [correct_shhs_waveform]
    if channel_name.casefold() in {"sao2", "spo2"}:
        return [correct_shhs_saturation]
    return []


def read_xml(fpath: str, annotator: str, start_date: pd.Timestamp) -> pd.DataFrame:
    """Load one SHHS XML annotation file into the common event-table format."""
    name = os.path.basename(fpath).split(".edf")[0]
    subset = name.split("-")[0]

    repo_folder = fpath.split("edfs")[0]

    xml_path = os.path.join(repo_folder, f"annotations-events-{annotator}", subset, f"{name}-{annotator}.xml")
    if annotator == "nsrr":
        xml_df = read_nsrr(xml_path)
    else:
        xml_df = read_profusion(xml_path)

    xml_df["Starttime"] = start_date + pd.to_timedelta(pd.to_numeric(xml_df["Start"], errors="raise"), unit="s")
    xml_df["Endtime"] = xml_df["Starttime"] + pd.to_timedelta(pd.to_numeric(xml_df["Duration"], errors="raise"), unit="s")

    columns = ["Label", "Starttime", "Endtime", "SourceLabel"] + (["desaturation_drop_pp"] if "desaturation_drop_pp" in xml_df else [])
    return xml_df.loc[xml_df["Endtime"] > xml_df["Starttime"], columns].copy()


class SHHS(BaseDataset):
    """Read SHHS EDF files together with NSRR or Profusion XML annotations."""

    def __init__(self,
            annotator: str = "nsrr",
            **kwargs: Any
        ) -> None:
        """Configure the SHHS adapter.

        Args:
            annotator: Primary annotation source to read.
            **kwargs: Forwarded to :class:`BaseDataset`.
        """
        if annotator not in ["nsrr", "profusion"]:
            raise ValueError(f"Unknown value for annotator given. Received {annotator}, but expected {{nsrr, profusion}}")
        self.annotator = annotator

        super().__init__(**kwargs)

    def has_extra_target(self) -> bool:
        """Return whether the alternate annotation source is available."""
        return True

    def get_extra_event_df(self, edf_path: str, start_datetime: pd.Timestamp) -> pd.DataFrame | None:
        """Load the alternate annotator XML as ``target_extra``."""
        try:
            if self.annotator == "profusion":
                df = read_xml(edf_path, "nsrr", start_datetime)
            else:
                df = read_xml(edf_path, "profusion", start_datetime)

            return df
        except FileNotFoundError:
            return None

    def supported_events(self) -> list[str]:
        return list(dict.fromkeys([*NSRR_EVENT_LABELS.values(), "other"]))

    def get_event_df(self, edf_path: str, start_datetime: pd.Timestamp) -> pd.DataFrame:
        """Load the primary SHHS annotation source for one EDF file."""
        return read_xml(edf_path, self.annotator, start_datetime)

