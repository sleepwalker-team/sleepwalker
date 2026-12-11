"""ISRUC dataset adapter and download helpers.

The repository uses this module to ingest ISRUC EDF recordings together with
annotator-specific Excel label files. It also contains an internal downloader
for the published RAR archives.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import traceback
from typing import Any

import pandas as pd
import rarfile
import requests
from tqdm import tqdm

from sleepwalker.datasets.Basedataset import BaseDataset
from sleepwalker.datasets.events import decode_event_labels
from sleepwalker.utils import logger

files = [
    'subgroupI/1.rar',
    'subgroupI/2.rar',
    'subgroupI/3.rar',
    'subgroupI/4.rar',
    'subgroupI/5.rar',
    'subgroupI/6.rar',
    'subgroupI/7.rar',
    'subgroupI/8.rar',
    'subgroupI/9.rar',
    'subgroupI/10.rar',
    'subgroupI/11.rar',
    'subgroupI/12.rar',
    'subgroupI/13.rar',
    'subgroupI/14.rar',
    'subgroupI/15.rar',
    'subgroupI/16.rar',
    'subgroupI/17.rar',
    'subgroupI/18.rar',
    'subgroupI/19.rar',
    'subgroupI/20.rar',
    'subgroupI/21.rar',
    'subgroupI/22.rar',
    'subgroupI/23.rar',
    'subgroupI/24.rar',
    'subgroupI/25.rar',
    'subgroupI/26.rar',
    'subgroupI/27.rar',
    'subgroupI/28.rar',
    'subgroupI/29.rar',
    'subgroupI/30.rar',
    'subgroupI/31.rar',
    'subgroupI/32.rar',
    'subgroupI/33.rar',
    'subgroupI/34.rar',
    'subgroupI/35.rar',
    'subgroupI/36.rar',
    'subgroupI/37.rar',
    'subgroupI/38.rar',
    'subgroupI/39.rar',
    'subgroupI/40.rar',
    'subgroupI/41.rar',
    'subgroupI/42.rar',
    'subgroupI/43.rar',
    'subgroupI/44.rar',
    'subgroupI/45.rar',
    'subgroupI/46.rar',
    'subgroupI/47.rar',
    'subgroupI/48.rar',
    'subgroupI/49.rar',
    'subgroupI/50.rar',
    'subgroupI/51.rar',
    'subgroupI/52.rar',
    'subgroupI/53.rar',
    'subgroupI/54.rar',
    'subgroupI/55.rar',
    'subgroupI/56.rar',
    'subgroupI/57.rar',
    'subgroupI/58.rar',
    'subgroupI/59.rar',
    'subgroupI/60.rar',
    'subgroupI/61.rar',
    'subgroupI/62.rar',
    'subgroupI/63.rar',
    'subgroupI/64.rar',
    'subgroupI/65.rar',
    'subgroupI/66.rar',
    'subgroupI/67.rar',
    'subgroupI/68.rar',
    'subgroupI/69.rar',
    'subgroupI/70.rar',
    'subgroupI/71.rar',
    'subgroupI/72.rar',
    'subgroupI/73.rar',
    'subgroupI/74.rar',
    'subgroupI/75.rar',
    'subgroupI/76.rar',
    'subgroupI/77.rar',
    'subgroupI/78.rar',
    'subgroupI/79.rar',
    'subgroupI/80.rar',
    'subgroupI/81.rar',
    'subgroupI/82.rar',
    'subgroupI/83.rar',
    'subgroupI/84.rar',
    'subgroupI/85.rar',
    'subgroupI/86.rar',
    'subgroupI/87.rar',
    'subgroupI/88.rar',
    'subgroupI/89.rar',
    'subgroupI/90.rar',
    'subgroupI/91.rar',
    'subgroupI/92.rar',
    'subgroupI/93.rar',
    'subgroupI/94.rar',
    'subgroupI/95.rar',
    'subgroupI/96.rar',
    'subgroupI/97.rar',
    'subgroupI/98.rar',
    'subgroupI/99.rar',
    'subgroupI/100.rar',
    'subgroupII/1.rar',
    'subgroupII/2.rar',
    'subgroupII/3.rar',
    'subgroupII/4.rar',
    'subgroupII/5.rar',
    'subgroupII/6.rar',
    'subgroupII/7.rar',
    'subgroupII/8.rar',
    'subgroupIII/1.rar',
    'subgroupIII/2.rar',
    'subgroupIII/3.rar',
    'subgroupIII/4.rar',
    'subgroupIII/5.rar',
    'subgroupIII/6.rar',
    'subgroupIII/7.rar',
    'subgroupIII/8.rar',
    'subgroupIII/9.rar',
    'subgroupIII/10.rar'
]

ISRUC_URL = "http://dataset.isr.uc.pt/ISRUC_Sleep"

def download_and_extract(download_url: str, out_path: str, prefix: str = "") -> None:
    """Download one ISRUC archive and extract its contents next to the archive."""
    response = requests.get(download_url, allow_redirects=True, stream=True)

    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024

    with tqdm(total=total_size, unit="B", unit_scale=True, desc=f"{prefix} downloading {download_url} to {out_path}") as progress_bar:
        if response.ok:
            with open(out_path, "wb") as out_f:
                for data in response.iter_content(block_size):
                    progress_bar.update(len(data))
                    out_f.write(data)
                # out_f.write(response.content)
        else:
            raise ValueError(f"Could not download file from URL {download_url}. " f"Received HTTP response with status code {response.status_code}")

    with tempfile.TemporaryDirectory() as temp_dir:
        with rarfile.RarFile(out_path) as opened_rar:
            opened_rar.extractall(temp_dir)

            for root, _, files in os.walk(temp_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    output_dir = os.path.dirname(out_path)
                    if file.endswith(".rec"):
                        new_file_path = os.path.join(output_dir, f"{file.split('.rec')[0]}.edf")
                    else:
                        new_file_path = os.path.join(output_dir, file)
                    shutil.move(file_path, new_file_path)

def download_dataset(out_folder: str, server_url: str, file_names: list[str]) -> None:
    """Download the configured ISRUC archives into a local folder."""
    os.makedirs(out_folder, exist_ok=True)

    for i, file_name in enumerate(file_names):
        if "subgroupIII" in file_name:
            group = "subgroupIII"
        elif "subgroupII" in file_name:
            group = "subgroupII"
        elif "subgroupI" in file_name:
            group = "subgroupI"
        else:
            raise ValueError(f"Could not find subgroup in file {file_name}. Dont know what to do.")

        os.makedirs(os.path.join(out_folder, group), exist_ok=True)

        out_file_path = os.path.join(os.path.join(out_folder, group), file_name.split("/")[1])
        download_url = server_url + f"/{file_name}"

        download_and_extract(download_url, out_file_path, prefix=f"[{i+1}/{len(file_names)}] ")

def load_dataframe(fpath: str, annotator: str = "s1", start_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Load one annotator spreadsheet into the repository event-table format.

    Args:
        fpath: EDF path whose sidecar spreadsheet should be read.
        annotator: Annotator suffix used in ISRUC sidecar filenames.
        start_date: Recording start timestamp used to construct absolute times.

    Returns:
        A dataframe containing ``Label``, ``Starttime``, and ``Endtime``.
    """
    try:
        name = os.path.basename(fpath).split(".edf")[0]
        # expected_header = ["Epoch", "Stage", "SpO2", "HR", "Events", "BPOS", "Txln", "TxEx", "Technote"]
        fname = f"{name}_{annotator}.xlsx"
        try:
            df = pd.read_excel(os.path.join(os.path.dirname(fpath), fname), engine='openpyxl')[["Epoch", "Stage"]].dropna()
        except (KeyError, ValueError):
            df = pd.read_excel(os.path.join(os.path.dirname(fpath), fname), engine='openpyxl', header=None, names=["Epoch", "Stage"] + [None] * 100)[["Epoch", "Stage"]].dropna()
        # if any(h not in df.columns for h in expected_header):
        #     raise ValueError(f"Header in {os.path.join(os.path.dirname(fpath), fname)} does not match expected header {expected_header}")
            # df = pd.read_excel(os.path.join(os.path.dirname(fpath), fname), engine='openpyxl', header=None)
            # df.columns = expected_header

        df = df.rename(columns={"Stage":"Label"})
        df["Starttime"] = df.apply(lambda row : start_date + pd.to_timedelta(f"{row['Epoch']*30} s"),axis=1)
        df["Endtime"] = df.apply(lambda row : start_date + pd.to_timedelta(f"{row['Epoch']*30} s") + pd.to_timedelta("30s"),axis=1)
        return df[["Label", "Starttime", "Endtime"]].dropna()
    except Exception as e:
        logger.warning(f"Error reading {fpath}. Error was {traceback.format_exc()}")
        raise e

ISRUC_EVENT_LABELS = {'wake': 'wake', 'w': 'wake', 'n1': 'n1', 'n2': 'n2', 'n3': 'n3', 'r': 'rem', 'rem': 'rem', 'no stage': 'unscored', 'u': 'unscored'}


class ISRUC(BaseDataset):
    """
    Dataset URL:
        https://sleeptight.isr.uc.pt/?page_id=48

    Dataset Summary
        Summary of core statistics for this dataset.

        n_patients: 111
        Durations:
            min     : 0 days 06:13:30
            max     : 0 days 08:51:00
            mean    : 0 days 07:30:03.750000
            median  : 0 days 07:28:15
            q25     : 0 days 07:07:37.500000
            q75     : 0 days 07:51:37.500000

        Channels:
            1. E1-M2                75.0%
            2. E2-M1                75.0%
            3. F3-M2                75.0%
            4. C3-M2                75.0%
            5. O1-M2                75.0%
            6. F4-M1                75.0%
            7. C4-M1                75.0%
            8. O2-M1                75.0%
            9. SpO2                 75.0%
            10. X1                   71.4%
            11. X3                   71.4%
            12. X2                   71.4%
            13. X5                   71.4%
            14. X6                   71.4%
            15. X7                   71.4%
            16. X4                   71.4%
            17. DC8                  71.4%
            18. X8                   71.4%
            19. DC4                  46.4%
            20. DC7                  36.6%
            21. 24                   28.6%
            22. 25                   28.6%
            23. 26                   28.6%
            24. 27                   28.6%
            25. 28                   28.6%
            26. 29                   28.6%
            27. DC01                 28.6%
            28. 30                   28.6%
            29. 31                   28.6%
            30. DC02                 28.6%
            31. DC3                  26.8%
            32. SaO2                 25.0%
            33. O2-A1                24.1%
            34. ROC-A1               24.1%
            35. O1-A2                24.1%
            36. C3-A2                24.1%
            37. C4-A1                24.1%
            38. LOC-A2               24.1%
            39. F4-A1                23.2%
            40. F3-A2                23.2%
            41. DC04                 18.8%
            42. DC5                  1.8%
            43. A1                   0.9%
            44. ROC                  0.9%
            45. A2                   0.9%
            46. C4                   0.9%
            47. O2                   0.9%
            48. LOC                  0.9%
            49. C3                   0.9%
            50. O1                   0.9%
            51. F3                   0.9%
            52. F4                   0.9%
            53. X7-X8                0.9%
            54. DC1                  0.9%
            55. DC2                  0.9%
            56. DC6                  0.9%

        Classes:
            - N
            - N1
            - N2
            - N3
            - R
            - U
            - W
            - n2
            - w
    """
    def __init__(self,
            annotator: Any = None,
            merge: bool = False,
            **kwargs: Any
        ) -> None:
        """Configure the ISRUC adapter.

        Args:
            annotator: Annotator ids to read from sidecar spreadsheets.
            merge: Whether to intersect annotations when more than one
                annotator is configured.
            **kwargs: Forwarded to :class:`BaseDataset`.
        """
        if annotator is None or len(annotator) == 0:
            annotator = ["1", "2"]
        elif isinstance(annotator, str):
            annotator = [annotator]
        else:
            annotator = list(annotator)

        self.annotator = annotator
        self.merge = merge

        super().__init__(**kwargs)

    def has_extra_target(self) -> bool:
        """Return whether a second annotator is exposed as ``target_extra``."""
        return len(self.annotator) > 1 and not self.merge

    def get_extra_event_df(self, edf_path: str, start_datetime: pd.Timestamp) -> pd.DataFrame | None:
        """Load the secondary annotator table when ``merge`` is disabled."""
        if len(self.annotator) <= 1 or self.merge:
            raise ValueError("This function should not have been called.")
        try:
            return decode_event_labels(load_dataframe(edf_path, self.annotator[1], start_datetime), mapping=ISRUC_EVENT_LABELS)
        except FileNotFoundError:
            return None

    def supported_events(self) -> list[str]:
        return list(dict.fromkeys([*ISRUC_EVENT_LABELS.values(), "other"]))

    def get_event_df(self, edf_path: str, start_datetime: pd.Timestamp) -> pd.DataFrame:
        """Load the primary ISRUC annotation table for one EDF recording.

        When multiple annotators are configured and ``merge`` is enabled, the
        adapter keeps only intervals that match across both annotators.
        """
        if len(self.annotator) > 1 and self.merge:
            df0 = load_dataframe(edf_path, self.annotator[0], start_datetime)
            df1 = load_dataframe(edf_path, self.annotator[1], start_datetime)
            return decode_event_labels(pd.merge(df0, df1, on=["Label", "Starttime", "Endtime"],how="inner"), mapping=ISRUC_EVENT_LABELS)
        if len(self.annotator) > 1:
            return decode_event_labels(load_dataframe(edf_path, self.annotator[0], start_datetime), mapping=ISRUC_EVENT_LABELS)
        return decode_event_labels(load_dataframe(edf_path, self.annotator[0], start_datetime), mapping=ISRUC_EVENT_LABELS)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download the ISRUC data.')
    parser.add_argument("--out", help='Folder to store the ISRUC dataset.', required=False, default=".")
    args = parser.parse_args()

    logger.info("Downloading ISRUC dataset")
    download_dataset(args.out, ISRUC_URL, files)
