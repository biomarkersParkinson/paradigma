"""Tests for creating windows and mapping their predictions back to samples."""

import numpy as np
import pandas as pd
import pytest

import paradigma.pipelines.gait_pipeline as gait_pipeline
from paradigma.config import GaitConfig, IMUConfig, TremorConfig
from paradigma.constants import DataColumns
from paradigma.pipelines.gait_pipeline import (
    extract_arm_activity_features,
    extract_gait_features,
)
from paradigma.pipelines.tremor_pipeline import extract_tremor_features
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


def create_segment_index(segment_lengths_s, gaps_s, fs):
    """Time and data segment number of recordings with gaps in between."""
    lengths = np.array(segment_lengths_s)
    starts = np.concatenate([[0], np.cumsum(lengths[:-1] + np.array(gaps_s))])
    return pd.DataFrame(
        {
            DataColumns.TIME: np.concatenate(
                [
                    start + np.arange(length * fs) / fs
                    for start, length in zip(starts, lengths)
                ]
            ),
            DataColumns.DATA_SEGMENT_NR: np.repeat(
                np.arange(1, len(lengths) + 1), lengths * fs
            ),
        }
    )


def create_imu_data(segment_lengths_s, gaps_s, fs=100):
    """Noise on all IMU channels, in data segments with gaps in between."""
    rng = np.random.default_rng(0)
    df = create_segment_index(segment_lengths_s, gaps_s, fs)
    config = IMUConfig()
    gravity_colnames = GaitConfig(step="gait").gravity_colnames
    return df.assign(
        **{
            colname: rng.normal(size=len(df))
            for colname in config.accelerometer_colnames
            + gravity_colnames
            + config.gyroscope_colnames
        }
    )


def test_gait_windows_do_not_cross_a_recording_gap():
    df = create_imu_data(segment_lengths_s=[8, 4, 7], gaps_s=[60, 60])

    df_features = extract_gait_features(df, GaitConfig(step="gait"))

    # The second segment (4 s) is shorter than one 6 s window
    np.testing.assert_allclose(
        df_features[DataColumns.TIME], [0, 1, 2, 132, 133], atol=1e-9
    )


def test_tremor_windows_do_not_cross_a_recording_gap():
    df = create_imu_data(segment_lengths_s=[10, 3, 9], gaps_s=[60, 60])

    df_features = extract_tremor_features(df, TremorConfig())

    # The second segment (3 s) is shorter than one 4 s window
    np.testing.assert_allclose(
        df_features[DataColumns.TIME], [0, 4, 133, 137], atol=1e-9
    )


@pytest.mark.parametrize(
    ("extract_features", "config"),
    [
        pytest.param(extract_gait_features, GaitConfig(step="gait"), id="gait"),
        pytest.param(extract_tremor_features, TremorConfig(), id="tremor"),
    ],
)
def test_features_need_one_data_segment_as_long_as_a_window(extract_features, config):
    df = create_imu_data(segment_lengths_s=[3, 3], gaps_s=[60])

    with pytest.raises(ValueError, match="data segments are shorter than"):
        extract_features(df, config)


def test_arm_activity_windows_stay_within_gait_segments():
    df = create_imu_data(segment_lengths_s=[8, 4, 2, 7], gaps_s=[5, 1, 30])

    df_features = extract_arm_activity_features(df, GaitConfig(step="arm_activity"))

    # The third segment (2 s) is shorter than one 3 s window
    expected = [*np.arange(7) * 0.75, 13, 13.75, *(50 + np.arange(6) * 0.75)]
    np.testing.assert_allclose(df_features[DataColumns.TIME], expected, atol=1e-9)


def test_arm_activity_windows_continue_only_across_short_non_gait_gaps():
    df = create_imu_data(segment_lengths_s=[8, 4, 2, 7], gaps_s=[5, 1, 30])
    df[DataColumns.DATA_SEGMENT_NR] = 1

    df_features = extract_arm_activity_features(df, GaitConfig(step="arm_activity"))

    # The second and third stretch, 1 s apart, form one gait segment of 6 s
    expected = np.concatenate(
        [start + np.arange(n) * 0.75 for start, n in [(0, 7), (13, 5), (50, 6)]]
    )
    np.testing.assert_allclose(df_features[DataColumns.TIME], expected, atol=1e-9)


@pytest.mark.parametrize(
    ("gap_s", "expected_times"),
    [
        pytest.param(1.4, [0, 0.75, 1.5], id="short_gap_is_bridged"),
        pytest.param(1.6, [0], id="long_gap_ends_the_segment"),
    ],
)
def test_gait_segment_continues_across_a_gap_of_up_to_1_5_s(gap_s, expected_times):
    df = create_imu_data(segment_lengths_s=[3, 2], gaps_s=[gap_s])
    df[DataColumns.DATA_SEGMENT_NR] = 1

    df_features = extract_arm_activity_features(df, GaitConfig(step="arm_activity"))

    np.testing.assert_allclose(df_features[DataColumns.TIME], expected_times, atol=1e-9)


def test_arm_activity_features_need_one_gait_segment_as_long_as_a_window():
    df = create_imu_data(segment_lengths_s=[2, 2], gaps_s=[5])

    with pytest.raises(ValueError, match="No windows were created"):
        extract_arm_activity_features(df, GaitConfig(step="arm_activity"))


def test_gait_pipeline_gives_no_arm_activity_prediction_to_non_gait(
    monkeypatch, tmp_path
):
    """Second 20 is not gait; arm activity windows continue across it."""

    def detect_gait_except_second_20(df, clf_package, parallel):
        just_below_threshold = clf_package.threshold - 0.01
        return np.where(
            df[DataColumns.TIME].round().between(15, 20), just_below_threshold, 1.0
        )

    quantified = []

    def record_quantified_samples(df, **kwargs):
        quantified.append(df)
        raise ValueError("Only the input is needed")

    monkeypatch.setattr(gait_pipeline, "detect_gait", detect_gait_except_second_20)
    monkeypatch.setattr(
        gait_pipeline, "filter_gait", lambda df, *args, **kwargs: np.arange(len(df))
    )
    monkeypatch.setattr(gait_pipeline, "quantify_arm_swing", record_quantified_samples)
    df = create_imu_data(segment_lengths_s=[41], gaps_s=[])
    df = df.drop(columns=GaitConfig(step="gait").gravity_colnames)

    gait_pipeline.run_gait_pipeline(df, watch_side="left", output_dir=tmp_path)

    # Preprocessing drops the last sample, so gait windows cover 0-40 s
    seconds = np.floor(quantified[0][DataColumns.TIME] + 1e-6)
    assert sorted(seconds.unique()) == [s for s in range(40) if s != 20]

    # The 49 windows of 300 gait samples start every 75 gait samples
    last_window = np.arange(39 * 100) // 75
    expected = (np.maximum(last_window - 3, 0) + np.minimum(last_window, 48)) / 2
    np.testing.assert_allclose(
        quantified[0][DataColumns.PRED_NO_OTHER_ARM_ACTIVITY_PROBA], expected
    )
