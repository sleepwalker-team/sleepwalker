import os
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from sleepwalker.datasets.Basedataset import BaseDataset
from sleepwalker.datasets.events import decode_event_labels


def convert_to_datetime(row, start_date: pd.Timestamp) -> datetime:  # noqa: ANN001
    row_ts = datetime.strptime(row, '%H:%M:%S')
    hours, minutes, seconds = row_ts.hour, row_ts.minute, row_ts.second
    year, month, day = start_date.year, start_date.month, start_date.day
    complete_date = datetime(year, month, day, hours, minutes, seconds)
    if complete_date <= start_date:
        complete_date += timedelta(days=1)

    return complete_date

SVUH_UCD_EVENT_LABELS = {'0': 'wake', '1': 'n1', '2': 'n2', '3': 'n3', '4': 'n3', '5': 'rem', '8': 'unscored', 'apnea-': 'apnea', 'apnea-c': 'central_apnea', 'apnea-o': 'obstructive_apnea', 'apnea-m': 'mixed_apnea', 'hyp-c': 'hypopnea', 'hyp-o': 'hypopnea', 'hyp-m': 'hypopnea'}


class SVUH_UCD(BaseDataset):
    """Dataset Summary
        Summary of core statistics for this dataset.

        n_patients: 25
        Durations:
            min     : 0 days 05:55:50
            max     : 0 days 07:42:39
            mean    : 0 days 06:56:03.920000
            median  : 0 days 06:53:18
            q25     : 0 days 06:34:00
            q75     : 0 days 07:26:31

        Channels:
            1. Lefteye              100.0%
            2. RightEye             100.0%
            3. EMG                  100.0%
            4. C3A2                 100.0%
            5. C4A1                 100.0%
            6. ECG                  100.0%
            7. SpO2                 100.0%
            8. Flow                 100.0%
            9. Sum                  100.0%
            10. Pulse                100.0%
            11. ribcage              100.0%
            12. abdo                 100.0%
            13. BodyPos              100.0%
            14. Sound                60.0%
            15. Soud                 40.0%
            16. Right leg            4.0%
            17. Left leg             4.0%

        Classes:
            - 0
            - 1
            - 2
            - 3
            - 4
            - 5
            - 8
            - apnea-
            - apnea-c
            - apnea-m
            - apnea-o
            - hyp-c
            - hyp-m
            - hyp-o
            - pb even
            - possib
            - possibl
            - possible
    """
    def __init__(self,
            end_align: bool = False,
            **kwargs: Any
        ) -> None:
        self.end_align = end_align
        super().__init__(**kwargs)

    def has_extra_target(self) -> bool:
        return False

    def supported_events(self) -> list[str]:
        return list(dict.fromkeys([*SVUH_UCD_EVENT_LABELS.values(), "other"]))

    def get_event_df(self, edf_path: str, start_datetime: pd.Timestamp) -> pd.DataFrame:
        repo_folder, filename = os.path.split(edf_path)
        pid = filename.split('.rec')[0]
        metadata = pd.read_excel(os.path.join(repo_folder, 'SubjectDetails.xls'))
        metadata['Study Number'] = metadata['Study Number'].str.lower()

        # Load and map corresponding sleep labels
        with open(os.path.join(repo_folder, f'{pid}_stage.txt')) as f:
            sleep_stages = list(f.read().splitlines())

        if self.end_align:
            # Assume that scoring ends at the end of the PSG measurements
            edf_duration = metadata[metadata['Study Number'] == pid]['No of data blocks in EDF'].item()
            txt_duration = len(sleep_stages)*30
            offset = max(edf_duration - txt_duration, 0)
            start_datetime = start_datetime + timedelta(seconds=offset)

        df_sleep = pd.DataFrame(columns=['Label', 'Starttime', 'Endtime'])
        df_sleep['Label'] = sleep_stages
        df_sleep['Starttime'] = [start_datetime + pd.to_timedelta(f'{i * 30} s') for i in range(len(sleep_stages))]
        df_sleep['Endtime'] = [start_datetime + pd.to_timedelta('30 s') + pd.to_timedelta(f'{i * 30} s') for i in range(len(sleep_stages))]

        # Now, also add the other respiratory events
        resp_events = pd.read_fwf(os.path.join(repo_folder, f'{pid}_respevt.txt'), infer_nrows=10, skiprows=2, names=['time', 'type', 'pb/cs', 'duration', 'desat_low', 'desat_drop', 'snore', 'arousal', 'B/T rate', 'B/T change'], header=0)
        resp_events = resp_events.dropna(subset=['duration'])
        resp_events['time'] = resp_events['time'].apply(lambda row: convert_to_datetime(row, start_datetime))
        df_resp = pd.DataFrame(columns=['Label', 'Starttime', 'Endtime'])
        df_resp['Label'] = resp_events['type'].str.lower()
        df_resp['Starttime'] = resp_events['time'].apply(pd.to_datetime)
        df_resp['Endtime'] = resp_events['time'].apply(pd.to_datetime) + resp_events['duration'].apply(lambda x: pd.to_timedelta(f'{x} s'))

        # Theoretically, we could get some readings of Arousal, Desaturation, Brachycardia and Tachycardia out of this, but they are very coarse and strange.
        # It seams that sleep stages and respiratory events are the best annotated ones

        df = pd.concat([df_sleep, df_resp])

        df["Label"] = df.apply(lambda row: None if row.Label is None else row.Label.lower().strip(), axis=1)
        df = df.dropna()
        return decode_event_labels(df, mapping=SVUH_UCD_EVENT_LABELS)
