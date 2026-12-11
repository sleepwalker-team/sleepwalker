# Window extraction

Configure a regular stride grid and the signal extent on either side of each anchor:

```yaml
stride: 30s
offset_left: 5s
offset_right: 35s
allow_partial_window: true
prepare_sample:
  name: sleepwalker.datasets.Basedataset.prepare_tensor_sample
  fill: reflect
```

An anchor `time` requests `[time - offset_left, time + offset_right)`. Its input
length, `window_size`, is the sum of both offsets. For the example above, anchors
0, 30 and 60 seconds request −5–35, 25–65 and 55–95 seconds. Accepted tensors
contain `round(window_size_seconds * sample_frequency)` samples per channel.
Offsets may fall between samples; resampling retains the requested grid origin.

With `allow_partial_window: false`, the dataset excludes requests that do not fit
inside the retained recording bounds. With it enabled, the dataset reads only
the available intersection. Existing annotation-gap filtering is retained.

`prepare_target` and `prepare_sample` receive `window_start` and `window_end`,
the two requested timestamps, alongside `time`, `patient` and their usual data.
Their DataFrame indices identify the available timestamps. Requested bounds are
callback arguments and are not automatically retained in returned items or batches.
There is no `expected_index`, recording-bound metadata, or separate window callback.

The sample callback fills or rejects incomplete signal and returns a tensor.
The standard `prepare_tensor_sample` supports `fill: edge` (default), `reflect`
(mirroring including the endpoint), and `reject`. Custom sample callbacks can use
`datasets.window.fill_signal(data, window_start, window_end, fill=...)`.
An accepted sample must have the expected temporal length and channel count.
Channel processors run on available signal before filling.

Target callbacks receive available annotations and choose labels using their
timestamps and the requested bounds. Filling signal does not extend annotations.
For example, the centre 30 seconds of the first requested MRA window are 0–30
seconds, even though the available signal starts at 0 rather than −5 seconds.

Dataset clones, paired inputs and NumPy caches carry the extraction offsets.
Replace dataset `total_input` configuration with both offsets; use a zero left
offset to preserve a previous window starting at its anchor. Stride now defaults
to 30 seconds, independently of input length. NumPy caches must be regenerated;
packages must be re-exported using format v3.

This extraction review retains the existing `output_contract` schema. Its output
offsets remain relative to the requested input start; package formatting and
expert scheduling account for the dataset's left extent. The deferred contract
refactor will be reviewed separately.
