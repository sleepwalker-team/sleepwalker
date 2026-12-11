from bisect import bisect_right

import torch

from sleepwalker.training.samplers import PatientSampler


class RangeDataset:
    def __init__(self, patient_lengths):
        self.patient_ranges = []
        lower = 0
        for length in patient_lengths:
            self.patient_ranges.append((lower, lower + length))
            lower += length
        self.length = lower

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return index

    def get_patient_ranges(self):
        return list(self.patient_ranges)


def patient_for_index(dataset, index):
    return bisect_right([upper for _, upper in dataset.patient_ranges], index)


def build_patient_sampler(dataset, **kwargs):
    generator = torch.Generator()
    generator.manual_seed(17)
    return PatientSampler(dataset, generator=generator, **kwargs)


def test_patient_sampler_balances_patients_and_repeats_only_when_needed():
    dataset = RangeDataset([1, 2, 4, 5])
    sampler = build_patient_sampler(dataset, num_samples=12, patients_per_epoch=2, patient_group_size=2)

    indices = list(sampler)
    patient_indices = [patient_for_index(dataset, index) for index in indices]
    selected = sampler.selected_patients()

    assert len(indices) == len(sampler) == 12
    assert patient_indices == selected * 6
    assert {patient: patient_indices.count(patient) for patient in selected} == dict.fromkeys(selected, 6)
    for patient in selected:
        patient_windows = [index for index in indices if patient_for_index(dataset, index) == patient]
        assert len(set(patient_windows)) == min(6, dataset.patient_ranges[patient][1] - dataset.patient_ranges[patient][0])
