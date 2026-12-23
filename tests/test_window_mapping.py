"""Tests for creating windows and mapping their predictions back to samples."""

import numpy as np
import pandas as pd
import pytest

from paradigma.constants import DataColumns
from paradigma.segmenting import tabulate_windows_per_segment
from paradigma.util import merge_predictions_with_timestamps

PROBA = DataColumns.PRED_GAIT_PROBA


def map_to_samples(times, start_times, probas, window_length_s, fs):
    return merge_predictions_with_timestamps(
        df_ts=pd.DataFrame({DataColumns.TIME: times}),
        df_predictions=pd.DataFrame({DataColumns.TIME: start_times, PROBA: probas}),
        pred_proba_colname=PROBA,
        window_length_s=window_length_s,
        fs=fs,
    )


def test_sample_gets_mean_probability_of_its_windows():
    result = map_to_samples(
        times=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25],
        start_times=[0.0, 0.5],
        probas=[0.2, 0.6],
        window_length_s=1,
        fs=4,
    )

    np.testing.assert_allclose(result[PROBA], [0.2, 0.2, 0.4, 0.4, 0.6, 0.6])


def test_samples_after_the_last_window_are_dropped():
    result = map_to_samples(
        times=[0.0, 0.25, 0.5, 0.75, 1.0],
        start_times=[0.0],
        probas=[0.2],
        window_length_s=1,
        fs=4,
    )

    assert result[DataColumns.TIME].tolist() == [0.0, 0.25, 0.5, 0.75]


def test_window_across_a_gap_covers_its_samples_on_both_sides():
    result = map_to_samples(
        times=[0.0, 0.25, 1.5, 1.75, 2.0, 2.25],
        start_times=[0.0, 1.5],
        probas=[0.2, 0.6],
        window_length_s=1,
        fs=4,
    )

    np.testing.assert_allclose(result[PROBA], [0.2, 0.2, 0.4, 0.4, 0.6, 0.6])


@pytest.mark.parametrize("fs", [30, 98, 99, 100, 101, 128, 200])
@pytest.mark.parametrize("first_time_s", [0.0, 0.005, 0.1234])
def test_mapping_does_not_depend_on_the_time_grid(fs, first_time_s):
    times = first_time_s + np.arange(10 * fs) / fs
    start_rows = np.arange(0, 7 * fs + 1, fs)

    result = map_to_samples(
        times=times,
        start_times=times[start_rows],
        probas=np.arange(len(start_rows)),
        window_length_s=3,
        fs=fs,
    )

    second = np.arange(10 * fs) // fs
    expected = (np.maximum(second - 2, 0) + np.minimum(second, 7)) / 2
    np.testing.assert_allclose(result[PROBA], expected)


@pytest.mark.parametrize("shift_samples", [-0.49, 0.49])
def test_start_time_matches_a_sample_within_half_a_sample(shift_samples):
    fs = 100
    times = np.arange(5 * fs) / fs

    result = map_to_samples(
        times, [1 + shift_samples / fs], [0.5], window_length_s=3, fs=fs
    )

    np.testing.assert_array_equal(result[DataColumns.TIME], times[fs : 4 * fs])


def test_inputs_are_not_changed_and_timestamps_not_rounded():
    df_ts = pd.DataFrame({DataColumns.TIME: np.arange(99) / 99})
    df_predictions = pd.DataFrame({DataColumns.TIME: [0.0], PROBA: [0.5]})
    df_ts_before, df_predictions_before = df_ts.copy(), df_predictions.copy()

    result = merge_predictions_with_timestamps(
        df_ts, df_predictions, PROBA, window_length_s=1, fs=99
    )

    np.testing.assert_array_equal(result[DataColumns.TIME], np.arange(99) / 99)
    pd.testing.assert_frame_equal(df_ts, df_ts_before)
    pd.testing.assert_frame_equal(df_predictions, df_predictions_before)


@pytest.mark.parametrize(
    "start_time",
    [
        pytest.param(-0.13, id="starts_before_the_first_sample"),
        pytest.param(1.0, id="starts_in_a_gap"),
        pytest.param(1.75, id="ends_after_the_last_sample"),
        pytest.param(9.0, id="starts_after_the_last_sample"),
    ],
)
def test_window_without_matching_samples_is_rejected(start_time):
    with pytest.raises(ValueError, match="do not match the samples"):
        map_to_samples(
            times=[0.0, 0.25, 1.5, 1.75, 2.0, 2.25],
            start_times=[start_time],
            probas=[0.5],
            window_length_s=1,
            fs=4,
        )


@pytest.mark.parametrize(
    "times",
    [
        pytest.param([0.0, 0.5, 0.25, 0.75], id="out_of_order"),
        pytest.param([0.0, 0.25, 0.25, 0.5], id="repeated"),
        pytest.param([0.0, 0.25, np.nan, 0.75], id="missing"),
    ],
)
def test_invalid_timestamps_are_rejected(times):
    with pytest.raises(ValueError, match="not strictly increasing"):
        map_to_samples(times, [0.0], [0.5], window_length_s=1, fs=4)


@pytest.mark.parametrize(
    ("segment_nrs", "expected"),
    [
        pytest.param(
            [1] * 5 + [2] * 3 + [3] * 4,
            [[0, 1, 2, 3], [1, 2, 3, 4], [8, 9, 10, 11]],
            id="short_segment_is_skipped",
        ),
        pytest.param(
            [1] * 4 + [2] * 4 + [1] * 4,
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
            id="segment_number_is_reused",
        ),
    ],
)
def test_windows_per_segment_never_mix_segments(segment_nrs, expected):
    df = pd.DataFrame({"segment": segment_nrs, "x": range(12)})

    windows = tabulate_windows_per_segment(
        df, ["x", "segment"], "segment", window_length_s=4, window_step_length_s=1, fs=1
    )

    assert windows[:, :, 0].tolist() == expected


def test_windows_per_segment_of_no_rows_are_empty():
    df = pd.DataFrame({"segment": [], "x": []})

    windows = tabulate_windows_per_segment(
        df, ["x", "segment"], "segment", window_length_s=4, window_step_length_s=1, fs=1
    )

    assert windows.shape == (0, 4, 2)
