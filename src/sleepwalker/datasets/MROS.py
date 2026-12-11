"""MROS dataset adapter for NSRR and Profusion XML sidecars."""

import os
from pathlib import Path
from typing import Any

import pandas as pd

from sleepwalker.datasets.Basedataset import BaseDataset
from sleepwalker.datasets.utils import NSRR_EVENT_LABELS, read_nsrr, read_profusion


def read_xml(fpath: str, annotator: str, start_date: pd.Timestamp) -> pd.DataFrame:
    """Load one MROS XML annotation file into the common event-table format."""
    name = Path(fpath).name.split(".edf")[0]
    subset = Path(fpath).parent.name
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


class MROS(BaseDataset):
    """MROS dataset.

    Dataset URL:
        https://sleepdata.org/datasets/mros
        https://sleepdata.org/datasets/mros/pages/equipment-mros1.md

    Summary of core statistics for this dataset.
        n_patients: 3839
        Durations:
            min     : 0 days 04:00:00
            max     : 1 days 10:59:03
            mean    : 0 days 11:29:12.651699974
            median  : 0 days 11:10:00
            q25     : 0 days 10:02:30
            q75     : 0 days 12:24:00

        Channels:
            1. SUM                  100.0%
            2. Airflow              100.0%
            3. HR                   99.9%
            4. STAT                 99.9%
            5. Position             99.9%
            6. C3                   99.8%
            7. C4                   99.8%
            8. DHR                  99.8%
            9. Leg L                73.4%
            10. ROC                  73.4%
            11. Thoracic             73.4%
            12. LOC                  73.4%
            13. Abdominal            73.4%
            14. SaO2                 73.4%
            15. Leg R                73.4%
            16. ECG R                73.3%
            17. L Chin               73.3%
            18. ECG L                73.3%
            19. R Chin               73.3%
            20. A1                   73.2%
            21. A2                   73.2%
            22. Cannula Flow         72.6%
            23. M1                   26.6%
            24. M2                   26.6%
            25. LegL                 26.6%
            26. LegR                 26.6%
            27. ECGL                 26.6%
            28. E1                   26.6%
            29. E2                   26.6%
            30. ECGR                 26.6%
            31. RChin                26.6%
            32. LChin                26.6%
            33. Chest                26.6%
            34. ABD                  26.6%
            35. SpO2                 26.6%
            36. CannulaFlow          25.4%
            37. L Chin-R Chin        0.2%
            38. C3-A2                0.2%
            39. C4-A1                0.2%
            40. ECG L-ECG R          0.2%
            41. CH37                 0.1%
            42. CH36                 0.0%

        Classes:
            - arousal resulting from respiratory effort|arousal (aro res)
            - arousal|arousal ()
            - arousal|arousal (aro limb)
            - arousal|arousal (asda)
            - asda arousal|arousal (asda)
            - central apnea|central apnea
            - hypopnea|hypopnea
            - limb movement - left|limb movement (left)
            - limb movement - right|limb movement (right)
            - mixed apnea|mixed apnea
            - narrow complex tachycardia|narrow complex tachycardia
            - obstructive apnea|obstructive apnea
            - periodic breathing|periodic breathing
            - periodic leg movement - left|plm (left)
            - periodic leg movement - right|plm (right)
            - rem sleep|5
            - respiratory artifact|respiratory artifact
            - respiratory effort related arousal|rera
            - spo2 artifact|spo2 artifact
            - spo2 desaturation|spo2 desaturation
            - spontaneous arousal|arousal (aro spont)
            - stage 1 sleep|1
            - stage 2 sleep|2
            - stage 3 sleep|3
            - stage 4 sleep|4
            - tachycardia|tachycardia
            - unscored|9
            - unsure|unsure
            - wake|0
    """
    def __init__(self,
            annotator: str = "nsrr",
            **kwargs: Any
        ) -> None:
        """Configure the MROS adapter.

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
        """Load the primary MROS annotation source for one EDF file."""
        return read_xml(edf_path, self.annotator, start_datetime)

