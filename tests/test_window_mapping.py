"""Tests for creating windows and mapping their predictions back to samples."""

import numpy as np
import pandas as pd
import pytest

from paradigma.constants import DataColumns
from paradigma.segmenting import tabulate_windows_per_segment
from paradigma.util import merge_predictions_with_timestamps

PROBA = DataColumns.PRED_GAIT_PROBA
START_ROW = DataColumns.WINDOW_START_ROW


def map_to_samples(times, start_rows, start_times, probas, window_length_s, fs):
    return merge_predictions_with_timestamps(
        df_ts=pd.DataFrame({DataColumns.TIME: times}),
        df_predictions=pd.DataFrame(
            {START_ROW: start_rows, DataColumns.TIME: start_times, PROBA: probas}
        ),
        pred_proba_colname=PROBA,
        window_length_s=window_length_s,
        fs=fs,
    )


@pytest.mark.parametrize(
    "start_rows",
    [
        pytest.param([0, 2], id="integer_rows"),
        pytest.param([0.0, 2.0], id="float_rows_from_a_file"),
    ],
)
def test_sample_gets_mean_probability_of_its_windows(start_rows):
    result = map_to_samples(
        times=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25],
        start_rows=start_rows,
        start_times=[0.0, 0.5],
        probas=[0.2, 0.6],
        window_length_s=1,
        fs=4,
    )

    np.testing.assert_allclose(result[PROBA], [0.2, 0.2, 0.4, 0.4, 0.6, 0.6])


@pytest.mark.parametrize(
    ("start_rows", "expected"),
    [
        pytest.param([1], [np.nan, 0.2, 0.2, np.nan], id="before_and_after_a_window"),
        pytest.param([], [np.nan] * 4, id="no_windows"),
    ],
)
def test_samples_outside_all_windows_are_kept_without_probability(start_rows, expected):
    times = np.array([0.0, 0.5, 1.0, 1.5])

    result = map_to_samples(
        times=times,
        start_rows=start_rows,
        start_times=times[np.array(start_rows, dtype=int)],
        probas=[0.2] * len(start_rows),
        window_length_s=1,
        fs=2,
    )

    np.testing.assert_array_equal(result[DataColumns.TIME], times)
    np.testing.assert_allclose(result[PROBA], expected)


def test_window_across_a_gap_covers_its_samples_on_both_sides():
    result = map_to_samples(
        times=[0.0, 0.25, 1.5, 1.75, 2.0, 2.25],
        start_rows=[0, 2],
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
        start_rows=start_rows,
        start_times=times[start_rows],
        probas=np.arange(len(start_rows)),
        window_length_s=3,
        fs=fs,
    )

    second = np.arange(10 * fs) // fs
    expected = (np.maximum(second - 2, 0) + np.minimum(second, 7)) / 2
    np.testing.assert_allclose(result[PROBA], expected)


@pytest.mark.parametrize("shift_samples", [-0.5, 0.5])
def test_start_time_may_be_rounded_by_up_to_half_a_sample(shift_samples):
    fs = 4
    times = np.arange(5 * fs) / fs

    result = map_to_samples(
        times, [fs], [1 + shift_samples / fs], [0.5], window_length_s=3, fs=fs
    )

    covered = result[DataColumns.TIME][result[PROBA].notna()]
    np.testing.assert_array_equal(covered, times[fs : 4 * fs])


def test_window_length_is_rounded_down_to_whole_samples():
    # 1.5 s at 3 Hz is 4.5 samples
    result = map_to_samples(np.arange(6) / 3, [0], [0.0], [0.5], 1.5, fs=3)

    assert result[PROBA].notna().sum() == 4


def test_rows_are_counted_by_position_and_not_by_index_label():
    df_ts = pd.DataFrame({DataColumns.TIME: [0.0, 1.0, 2.0]}, index=[7, 0, 1])
    df_predictions = pd.DataFrame(
        {START_ROW: [0], DataColumns.TIME: [0.0], PROBA: [0.5]}
    )

    result = merge_predictions_with_timestamps(
        df_ts, df_predictions, PROBA, window_length_s=2, fs=1
    )

    np.testing.assert_array_equal(result[PROBA], [0.5, 0.5, np.nan])


def test_inputs_are_not_changed_and_timestamps_not_rounded():
    df_ts = pd.DataFrame({DataColumns.TIME: np.arange(99) / 99})
    df_predictions = pd.DataFrame(
        {START_ROW: [0], DataColumns.TIME: [0.0], PROBA: [0.5]}
    )
    df_ts_before, df_predictions_before = df_ts.copy(), df_predictions.copy()

    result = merge_predictions_with_timestamps(
        df_ts, df_predictions, PROBA, window_length_s=1, fs=99
    )

    np.testing.assert_array_equal(result[DataColumns.TIME], np.arange(99) / 99)
    pd.testing.assert_frame_equal(df_ts, df_ts_before)
    pd.testing.assert_frame_equal(df_predictions, df_predictions_before)


@pytest.mark.parametrize(
    ("start_row", "start_time"),
    [
        pytest.param(-5, 0.25, id="starts_before_the_first_row"),
        pytest.param(3, 1.75, id="ends_after_the_last_row"),
        pytest.param(9, 4.0, id="starts_after_the_last_row"),
        pytest.param(1, 0.25 + 0.51 / 4, id="time_is_later_than_at_its_row"),
        pytest.param(1, 0.25 - 0.51 / 4, id="time_is_earlier_than_at_its_row"),
        pytest.param(1, np.nan, id="time_is_missing"),
    ],
)
def test_one_window_that_does_not_match_its_samples_is_rejected(start_row, start_time):
    with pytest.raises(ValueError, match="do not match the samples"):
        map_to_samples(
            times=[0.0, 0.25, 1.5, 1.75, 2.0, 2.25],
            start_rows=[0, start_row],
            start_times=[0.0, start_time],
            probas=[0.5, 0.5],
            window_length_s=1,
            fs=4,
        )


def test_predictions_without_start_rows_are_rejected():
    df_ts = pd.DataFrame({DataColumns.TIME: [0.0, 1.0]})
    df_predictions = pd.DataFrame({DataColumns.TIME: [0.0], PROBA: [0.5]})

    with pytest.raises(ValueError, match="no column 'window_start_row'"):
        merge_predictions_with_timestamps(
            df_ts, df_predictions, PROBA, window_length_s=1, fs=1
        )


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
