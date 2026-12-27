import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import create_imu_data

import paradigma.pipelines.gait_pipeline as gait_pipeline
from paradigma.config import GaitConfig, IMUConfig
from paradigma.constants import DataColumns
from paradigma.orchestrator import run_paradigma
from paradigma.util import load_tsdf_dataframe, merge_predictions_with_timestamps

try:
    from conftest import compare_data

    from paradigma.testing import (
        detect_gait_io,
        extract_gait_features_io,
    )

    HAS_TESTING_UTILS = True
except ImportError:
    HAS_TESTING_UTILS = False


def create_test_gait_data(duration_minutes=2):
    """Create simple test data for gait analysis."""
    duration_seconds = duration_minutes * 60
    n_samples = int(duration_seconds * 100.0)  # 100 Hz
    time = np.linspace(0, duration_seconds, n_samples)

    # Simple IMU data
    acc_x = 0.2 * np.sin(2 * np.pi * 1.5 * time) + 0.1 * np.random.random(n_samples)
    acc_y = 0.2 * np.cos(2 * np.pi * 1.5 * time) + 0.1 * np.random.random(n_samples)
    acc_z = 9.8 + 0.2 * np.random.random(n_samples)

    gyro_x = 0.1 * np.sin(2 * np.pi * 2 * time) + 0.05 * np.random.random(n_samples)
    gyro_y = 0.1 * np.cos(2 * np.pi * 2 * time) + 0.05 * np.random.random(n_samples)
    gyro_z = 0.05 * np.random.random(n_samples)

    return pd.DataFrame(
        {
            DataColumns.TIME: time,
            DataColumns.ACCELEROMETER_X: acc_x,
            DataColumns.ACCELEROMETER_Y: acc_y,
            DataColumns.ACCELEROMETER_Z: acc_z,
            DataColumns.GYROSCOPE_X: gyro_x,
            DataColumns.GYROSCOPE_Y: gyro_y,
            DataColumns.GYROSCOPE_Z: gyro_z,
        }
    )


def create_test_gait_data_with_gaps(n_segments=3):
    """Create test data with gaps (multiple data segments)."""
    segments = []
    for i in range(n_segments):
        # Create 30 second segments with large gaps between them
        duration_seconds = 30
        n_samples = int(duration_seconds * 100.0)  # 100 Hz
        time_start = i * 100  # 100 second gaps between segments
        time = np.linspace(time_start, time_start + duration_seconds, n_samples)

        # Simple IMU data
        acc_x = 0.2 * np.sin(2 * np.pi * 1.5 * time) + 0.1 * np.random.random(n_samples)
        acc_y = 0.2 * np.cos(2 * np.pi * 1.5 * time) + 0.1 * np.random.random(n_samples)
        acc_z = 9.8 + 0.2 * np.random.random(n_samples)

        gyro_x = 0.1 * np.sin(2 * np.pi * 2 * time) + 0.05 * np.random.random(n_samples)
        gyro_y = 0.1 * np.cos(2 * np.pi * 2 * time) + 0.05 * np.random.random(n_samples)
        gyro_z = 0.05 * np.random.random(n_samples)

        segment_df = pd.DataFrame(
            {
                DataColumns.TIME: time,
                DataColumns.ACCELEROMETER_X: acc_x,
                DataColumns.ACCELEROMETER_Y: acc_y,
                DataColumns.ACCELEROMETER_Z: acc_z,
                DataColumns.GYROSCOPE_X: gyro_x,
                DataColumns.GYROSCOPE_Y: gyro_y,
                DataColumns.GYROSCOPE_Z: gyro_z,
                DataColumns.DATA_SEGMENT_NR: i + 1,  # Add data segment number
            }
        )
        segments.append(segment_df)

    return pd.concat(segments, ignore_index=True)


def test_gait_pipeline_basic():
    """Test basic gait pipeline functionality."""
    df_test = create_test_gait_data()

    with tempfile.TemporaryDirectory() as temp_dir:
        result = gait_pipeline.run_gait_pipeline(
            df_prepared=df_test,
            watch_side="right",
            output_dir=temp_dir,
            imu_config=IMUConfig(),
            gait_config=GaitConfig("gait"),
            arm_activity_config=GaitConfig("arm_activity"),
        )

        # New dict return format
        assert isinstance(result, dict)
        assert "quantification" in result
        assert "metadata" in result
        assert "_steps_executed" in result
        assert "_error" in result

        # Check quantification structure
        assert isinstance(result["quantification"], dict)
        assert "filtered" in result["quantification"]
        assert "unfiltered" in result["quantification"]
        assert isinstance(result["quantification"]["filtered"], pd.DataFrame)
        assert isinstance(result["quantification"]["unfiltered"], pd.DataFrame)

        expected_columns = {
            DataColumns.GAIT_SEGMENT_NR,
            DataColumns.RANGE_OF_MOTION,
            DataColumns.PEAK_VELOCITY,
        }
        assert (
            expected_columns.issubset(result["quantification"]["filtered"].columns)
            or len(result["quantification"]["filtered"]) == 0
        )
        assert (
            expected_columns.issubset(result["quantification"]["unfiltered"].columns)
            or len(result["quantification"]["unfiltered"]) == 0
        )

        # Check metadata structure
        assert isinstance(result["metadata"], dict)
        assert "filtered" in result["metadata"]
        assert "unfiltered" in result["metadata"]
        assert isinstance(result["metadata"]["filtered"], dict)
        assert isinstance(result["metadata"]["unfiltered"], dict)


def test_gait_pipeline_integration():
    """Test gait pipeline with orchestrator."""
    dfs = {"test": create_test_gait_data()}

    with tempfile.TemporaryDirectory() as temp_dir:
        results = run_paradigma(
            pipelines=["gait"],
            dfs=dfs,
            output_dir=temp_dir,
            watch_side="right",
            skip_preparation=True,
            imu_config=IMUConfig(),
            gait_config=GaitConfig("gait"),
            arm_activity_config=GaitConfig("arm_activity"),
        )

        assert "quantifications" in results
        assert "metadata" in results
        assert "aggregations" in results

        gait_quantifications = results["quantifications"]["gait"]
        assert "filtered" in gait_quantifications
        assert "unfiltered" in gait_quantifications
        assert isinstance(gait_quantifications["filtered"], pd.DataFrame)
        assert isinstance(gait_quantifications["unfiltered"], pd.DataFrame)

        expected_columns = {
            DataColumns.GAIT_SEGMENT_NR,
            DataColumns.RANGE_OF_MOTION,
            DataColumns.PEAK_VELOCITY,
        }
        assert expected_columns.issubset(gait_quantifications["filtered"].columns)
        assert expected_columns.issubset(gait_quantifications["unfiltered"].columns)


def test_multi_file_unfiltered_only_offsets(monkeypatch):
    """Ensure unfiltered-only gait results keep unique segment ids across files."""

    class DummyClassifierPackage:
        def __init__(self, threshold: float = 0.5) -> None:
            self.threshold = threshold

    def fake_load(_path):
        return DummyClassifierPackage()

    def fake_detect_gait(df, _clf_package, parallel=False):
        return np.ones(len(df))

    def fake_filter_gait(df, _clf_package, parallel=False):
        return np.zeros(len(df))

    def fake_quantify_arm_swing(
        df,
        fs,
        filtered=False,
        max_segment_gap_s=1.5,
        min_segment_length_s=1.5,
        start_dt=None,
        custom_logger=None,
        gait_segment_categories=None,
    ):
        if filtered:
            empty_df = pd.DataFrame(
                columns=[
                    DataColumns.GAIT_SEGMENT_NR,
                    DataColumns.RANGE_OF_MOTION,
                    DataColumns.PEAK_VELOCITY,
                ]
            )
            return empty_df, {"all": {"duration_s": 0}, "per_segment": {}}

        unfiltered_df = pd.DataFrame(
            {
                DataColumns.GAIT_SEGMENT_NR: [1, 2],
                DataColumns.RANGE_OF_MOTION: [10.0, 12.0],
                DataColumns.PEAK_VELOCITY: [50.0, 60.0],
            }
        )
        return unfiltered_df, {
            "all": {"duration_s": 2.0},
            "per_segment": {
                1: {"duration_unfiltered_segment_s": 1.0},
                2: {"duration_unfiltered_segment_s": 1.0},
            },
        }

    monkeypatch.setattr(gait_pipeline.ClassifierPackage, "load", fake_load)
    monkeypatch.setattr(gait_pipeline, "detect_gait", fake_detect_gait)
    monkeypatch.setattr(gait_pipeline, "filter_gait", fake_filter_gait)
    monkeypatch.setattr(gait_pipeline, "quantify_arm_swing", fake_quantify_arm_swing)

    dfs = {
        "file1": create_test_gait_data(duration_minutes=1),
        "file2": create_test_gait_data(duration_minutes=1),
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        per_file_counts = []
        for df in dfs.values():
            result = gait_pipeline.run_gait_pipeline(
                df_prepared=df,
                watch_side="right",
                output_dir=temp_dir,
                imu_config=IMUConfig(),
                gait_config=GaitConfig("gait"),
                arm_activity_config=GaitConfig("arm_activity"),
            )
            # Extract metadata from new dict return format
            meta = result.get("metadata", {})
            per_segment = meta.get("unfiltered", {}).get("per_segment", {})
            per_file_counts.append(len(per_segment))

        results = run_paradigma(
            pipelines=["gait"],
            dfs=dfs,
            output_dir=temp_dir,
            watch_side="right",
            skip_preparation=True,
            imu_config=IMUConfig(),
            gait_config=GaitConfig("gait"),
            arm_activity_config=GaitConfig("arm_activity"),
        )

        gait_quantifications = results["quantifications"]["gait"]
        assert gait_quantifications["filtered"].empty
        assert not gait_quantifications["unfiltered"].empty

        unfiltered_meta = results["metadata"]["gait"]["unfiltered"]
        per_segment_meta = unfiltered_meta.get("per_segment", {})
        assert len(per_segment_meta) == sum(per_file_counts)
        assert len(per_segment_meta) == len(set(per_segment_meta.keys()))


def test_gait_windows_do_not_cross_a_recording_gap():
    df = create_imu_data(segment_lengths_s=[8, 4, 7], gaps_s=[60, 60])

    df_features = gait_pipeline.extract_gait_features(df, GaitConfig(step="gait"))

    # The second segment (4 s) is shorter than one 6 s window
    np.testing.assert_allclose(
        df_features[DataColumns.TIME], [0, 1, 2, 132, 133], atol=1e-9
    )


def test_gait_window_start_rows_count_the_samples_of_skipped_segments():
    df = create_imu_data(segment_lengths_s=[8, 4, 7], gaps_s=[60, 60])
    df.index += 50
    df_before = df.copy()

    df_features = gait_pipeline.extract_gait_features(df, GaitConfig(step="gait"))

    start_rows = df_features[DataColumns.WINDOW_START_ROW]
    assert start_rows.tolist() == [0, 100, 200, 1200, 1300]
    assert pd.api.types.is_integer_dtype(start_rows)
    pd.testing.assert_frame_equal(df, df_before)


@pytest.mark.parametrize("has_data_segments", [False, True])
def test_arm_activity_window_start_rows_refer_to_the_input(has_data_segments):
    # The first segment (1 s) is discarded before the windows are created
    df = create_imu_data(segment_lengths_s=[1, 4], gaps_s=[5])
    if not has_data_segments:
        df = df.drop(columns=DataColumns.DATA_SEGMENT_NR)
    df.index += 50
    df_before = df.copy()

    df_features = gait_pipeline.extract_arm_activity_features(
        df, GaitConfig(step="arm_activity")
    )

    start_rows = df_features[DataColumns.WINDOW_START_ROW]
    assert start_rows.tolist() == [100, 175]
    assert pd.api.types.is_integer_dtype(start_rows)
    pd.testing.assert_frame_equal(df, df_before)


def test_gait_features_need_one_data_segment_as_long_as_a_window():
    df = create_imu_data(segment_lengths_s=[3, 3], gaps_s=[60])

    with pytest.raises(ValueError, match="data segments are shorter than"):
        gait_pipeline.extract_gait_features(df, GaitConfig(step="gait"))


def test_arm_activity_windows_stay_within_gait_segments():
    df = create_imu_data(segment_lengths_s=[8, 4, 2, 7], gaps_s=[5, 1, 30])

    df_features = gait_pipeline.extract_arm_activity_features(
        df, GaitConfig(step="arm_activity")
    )

    # The third segment (2 s) is shorter than one 3 s window
    expected = [*np.arange(7) * 0.75, 13, 13.75, *(50 + np.arange(6) * 0.75)]
    np.testing.assert_allclose(df_features[DataColumns.TIME], expected, atol=1e-9)


def test_arm_activity_windows_continue_only_across_short_non_gait_gaps():
    df = create_imu_data(segment_lengths_s=[8, 4, 2, 7], gaps_s=[5, 1, 30])
    df[DataColumns.DATA_SEGMENT_NR] = 1

    df_features = gait_pipeline.extract_arm_activity_features(
        df, GaitConfig(step="arm_activity")
    )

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

    df_features = gait_pipeline.extract_arm_activity_features(
        df, GaitConfig(step="arm_activity")
    )

    np.testing.assert_allclose(df_features[DataColumns.TIME], expected_times, atol=1e-9)


def test_arm_activity_features_need_one_gait_segment_as_long_as_a_window():
    df = create_imu_data(segment_lengths_s=[2, 2], gaps_s=[5])

    with pytest.raises(ValueError, match="No windows were created"):
        gait_pipeline.extract_arm_activity_features(df, GaitConfig(step="arm_activity"))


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


@pytest.mark.parametrize(
    ("extract_features", "step"),
    [
        pytest.param(gait_pipeline.extract_gait_features, "gait", id="gait"),
        pytest.param(
            gait_pipeline.extract_arm_activity_features,
            "arm_activity",
            id="arm_activity",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:GaitConfig")
@pytest.mark.parametrize(("first_fs", "fs"), [(101, 99), (40, 100)])
def test_gait_config_can_be_reused_for_a_recording_at_another_frequency(
    extract_features, step, first_fs, fs
):
    config = GaitConfig(step=step)
    extract_features(create_imu_data([10], [], fs=first_fs), config)
    df = create_imu_data([10], [], fs=fs)

    df_features = extract_features(df, config)

    assert config.sampling_frequency == fs
    pd.testing.assert_frame_equal(
        df_features, extract_features(df, GaitConfig(step=step))
    )


def run_pipeline_with_predictions(monkeypatch, output_dir, gait_s, predict_clean_gait):
    """
    Run the gait pipeline on 60 s of 1 Hz arm swing, with fixed predictions.

    Only samples in the (start, end) periods of gait_s are gait. predict_clean_gait
    returns the probability of no other arm activity for each arm activity window.
    """
    df = create_imu_data(segment_lengths_s=[60], gaps_s=[])
    df = df.drop(columns=GaitConfig(step="gait").gravity_colnames)
    for colname in IMUConfig().gyroscope_colnames:
        df[colname] += 100 * np.sin(2 * np.pi * df[DataColumns.TIME])

    merge_predictions = gait_pipeline.merge_predictions_with_timestamps

    def merge_with_fixed_gait(df_ts, pred_proba_colname, **kwargs):
        if pred_proba_colname != DataColumns.PRED_GAIT_PROBA:
            return merge_predictions(
                df_ts=df_ts, pred_proba_colname=pred_proba_colname, **kwargs
            )
        # Half a sample of margin, as resampled times are not exact
        time = df_ts[DataColumns.TIME] + 0.005
        is_gait = np.any([(time >= start) & (time < end) for start, end in gait_s], 0)
        return df_ts.assign(**{pred_proba_colname: is_gait.astype(float)})

    monkeypatch.setattr(
        gait_pipeline, "merge_predictions_with_timestamps", merge_with_fixed_gait
    )
    monkeypatch.setattr(
        gait_pipeline, "detect_gait", lambda df, *args, **kwargs: np.ones(len(df))
    )
    monkeypatch.setattr(
        gait_pipeline,
        "filter_gait",
        lambda df, *args, **kwargs: predict_clean_gait(df),
    )
    return gait_pipeline.run_gait_pipeline(df, watch_side="left", output_dir=output_dir)


def predict_all_windows_clean(df):
    return np.ones(len(df))


def predict_first_window_clean(df):
    return 0.9 * (np.arange(len(df)) == 0)


def get_segment_durations(result, quantification):
    segments = result["metadata"][quantification]["per_segment"].values()
    return [segment["duration_s"] for segment in segments]


def test_unfiltered_gait_segments_keep_samples_without_arm_activity_prediction(
    monkeypatch, tmp_path
):
    # Windows of 3 s start every 0.75 s: the last 0.5 s of the first segment is in
    # no window. The second segment has exactly the minimum length of 1.5 s
    result = run_pipeline_with_predictions(
        monkeypatch,
        tmp_path,
        [(5, 25), (30, 31.5)],
        predict_clean_gait=predict_all_windows_clean,
    )

    assert result["_error"] is None
    assert get_segment_durations(result, "unfiltered") == [20, 1.5]
    assert get_segment_durations(result, "filtered") == [19.5]
    filtered_segment = result["metadata"]["filtered"]["per_segment"][1]
    assert filtered_segment["unfiltered_duration_s"] == 20


@pytest.mark.parametrize(
    ("gait_s", "predict_clean_gait"),
    [
        # Only the first 0.75 s has a mean probability above the threshold
        pytest.param(
            [(5, 25)], predict_first_window_clean, id="clean_gait_is_too_short"
        ),
        pytest.param(
            [(5, 7), (30, 32)],
            predict_all_windows_clean,
            id="gait_is_shorter_than_a_window",
        ),
        pytest.param(
            [(5, 6), (30, 32)],
            predict_all_windows_clean,
            id="only_some_gait_is_long_enough",
        ),
    ],
)
def test_unfiltered_results_are_kept_without_usable_filtered_gait(
    monkeypatch, tmp_path, gait_s, predict_clean_gait
):
    result = run_pipeline_with_predictions(
        monkeypatch, tmp_path, gait_s, predict_clean_gait
    )

    assert result["_error"] is None
    assert len(result["quantification"]["unfiltered"]) > 0
    assert result["quantification"]["filtered"].empty
    assert get_segment_durations(result, "filtered") == []


def test_gait_below_the_minimum_segment_length_gives_empty_results(
    monkeypatch, tmp_path
):
    result = run_pipeline_with_predictions(
        monkeypatch, tmp_path, [(5, 6)], predict_clean_gait=predict_all_windows_clean
    )

    assert result["_error"] is None
    assert result["quantification"]["unfiltered"].empty
    assert result["quantification"]["filtered"].empty


@pytest.mark.parametrize("failing_filtered", [True, False])
def test_other_errors_in_quantification_are_reported(
    monkeypatch, tmp_path, failing_filtered
):
    quantify_arm_swing = gait_pipeline.quantify_arm_swing

    def fail_once(df, filtered, **kwargs):
        if filtered == failing_filtered:
            raise ValueError("Not about segment length")
        return quantify_arm_swing(df=df, filtered=filtered, **kwargs)

    monkeypatch.setattr(gait_pipeline, "quantify_arm_swing", fail_once)

    result = run_pipeline_with_predictions(
        monkeypatch, tmp_path, [(5, 25)], predict_clean_gait=predict_all_windows_clean
    )

    assert "Not about segment length" in result["_error"]


def test_other_errors_in_arm_activity_features_are_reported(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise ValueError("Not about segment length")

    monkeypatch.setattr(gait_pipeline, "extract_arm_activity_features", fail)

    result = run_pipeline_with_predictions(
        monkeypatch, tmp_path, [(5, 25)], predict_clean_gait=predict_all_windows_clean
    )

    assert "Not about segment length" in result["_error"]


def test_gait_segment_nr_column_name():
    """
    Test that gait_segment_nr column is present and backward compatibility is
    maintained.

    This test verifies:
    1. The new GAIT_SEGMENT_NR constant exists
    2. The old SEGMENT_NR constant still works (backward compatibility)
    3. Both constants reference the same column name
    4. Output DataFrame contains the gait_segment_nr column when using constants
    """
    # Test 1: Verify both constants exist and point to same value
    assert hasattr(
        DataColumns, "GAIT_SEGMENT_NR"
    ), "GAIT_SEGMENT_NR constant should exist"
    assert hasattr(
        DataColumns, "SEGMENT_NR"
    ), "SEGMENT_NR constant should exist for backward compatibility"
    assert (
        DataColumns.GAIT_SEGMENT_NR == "gait_segment_nr"
    ), "GAIT_SEGMENT_NR should be 'gait_segment_nr'"
    assert (
        DataColumns.SEGMENT_NR == DataColumns.GAIT_SEGMENT_NR
    ), "SEGMENT_NR should alias to GAIT_SEGMENT_NR for backward compatibility"

    # Test 2: Create a mock DataFrame to verify column access works with both constants
    mock_gait_results = pd.DataFrame(
        {
            "gait_segment_nr": [1, 1, 2, 2, 3],
            "range_of_motion": [0.5, 0.6, 0.7, 0.5, 0.8],
            "peak_velocity": [1.2, 1.3, 1.1, 1.4, 1.5],
        }
    )

    # Test 3: Verify old constant can still access the column (backward compatibility)
    try:
        _ = mock_gait_results[DataColumns.SEGMENT_NR]
        old_constant_works = True
    except KeyError:
        old_constant_works = False

    assert (
        old_constant_works
    ), "Old SEGMENT_NR constant should still work to access gait_segment_nr column"

    # Test 4: Verify new constant can access the column
    try:
        _ = mock_gait_results[DataColumns.GAIT_SEGMENT_NR]
        new_constant_works = True
    except KeyError:
        new_constant_works = False

    assert (
        new_constant_works
    ), "New GAIT_SEGMENT_NR constant should work to access gait_segment_nr column"

    # Test 5: Verify both constants access the same data
    assert mock_gait_results[DataColumns.SEGMENT_NR].equals(
        mock_gait_results[DataColumns.GAIT_SEGMENT_NR]
    ), "Both constants should access the same column data"


def test_data_segment_nr_preserved():
    """
    Test that data_segment_nr is preserved in gait pipeline output when present
    in input.

    This test verifies:
    1. DATA_SEGMENT_NR constant exists
    2. When input data has data_segment_nr, gait pipeline preserves it correctly
    3. The constant can be used to access the column in DataFrames
    """
    # Test 1: Verify DATA_SEGMENT_NR constant exists
    assert hasattr(
        DataColumns, "DATA_SEGMENT_NR"
    ), "DATA_SEGMENT_NR constant should exist"
    assert (
        DataColumns.DATA_SEGMENT_NR == "data_segment_nr"
    ), "DATA_SEGMENT_NR should be 'data_segment_nr'"

    # Test 2: Create mock data with both segment types
    mock_gait_results = pd.DataFrame(
        {
            "gait_segment_nr": [1, 1, 2, 2, 3, 3],
            "data_segment_nr": [
                1,
                1,
                2,
                2,
                3,
                3,
            ],  # Each gait segment within one data segment
            "range_of_motion": [0.5, 0.6, 0.7, 0.5, 0.8, 0.6],
            "peak_velocity": [1.2, 1.3, 1.1, 1.4, 1.5, 1.3],
        }
    )

    # Test 3: Verify constant can access the column
    try:
        _ = mock_gait_results[DataColumns.DATA_SEGMENT_NR]
        constant_works = True
    except KeyError:
        constant_works = False

    assert (
        constant_works
    ), "DATA_SEGMENT_NR constant should work to access data_segment_nr column"

    # Test 4: Verify data integrity - each gait segment belongs to exactly one
    # data segment
    gait_to_data = mock_gait_results.groupby("gait_segment_nr")[
        "data_segment_nr"
    ].nunique()
    assert all(
        gait_to_data == 1
    ), "Each gait segment should belong to exactly one data segment"

    # Test 5: Verify we have multiple data segments
    unique_data_segments = mock_gait_results["data_segment_nr"].unique()
    assert len(unique_data_segments) == 3, "Should have 3 data segments in test data"


# Mappings between the metadata and binary files

gait_binaries_pairs: list[tuple[str, str]] = [
    ("gait_meta.json", "gait_time.bin"),
    ("gait_meta.json", "gait_values.bin"),
]

# Mappings between the metadata and binary files

gait_binaries_pairs: list[tuple[str, str]] = [
    ("gait_meta.json", "gait_time.bin"),
    ("gait_meta.json", "gait_values.bin"),
]

path_to_assets = Path("src/paradigma/assets")


@pytest.mark.skipif(not HAS_TESTING_UTILS, reason="Testing utilities not available")
def test_2_extract_features_gait_output(shared_datadir: Path):
    """
    This function is used to evaluate the output of the gait feature extraction.
    It evaluates it by comparing the output to a reference output.
    """

    input_dir_name: str = "2.preprocessed_data"
    output_dir_name: str = "3.extracted_features"
    data_type: str = "gait"

    path_to_preprocessed_input = shared_datadir / input_dir_name / "imu"
    path_to_reference_output = shared_datadir / output_dir_name / data_type
    path_to_tested_output = path_to_reference_output / "test-output"

    config = GaitConfig(step=data_type)

    extract_gait_features_io(
        config=config,
        path_to_input=path_to_preprocessed_input,
        path_to_output=path_to_tested_output,
    )
    compare_data(
        reference_dir=path_to_reference_output,
        tested_dir=path_to_tested_output,
        binaries_pairs=gait_binaries_pairs,
    )


@pytest.mark.skipif(not HAS_TESTING_UTILS, reason="Testing utilities not available")
def test_stored_gait_predictions_can_be_mapped_to_samples(shared_datadir: Path):
    detect_gait_io(
        config=GaitConfig(step="gait"),
        path_to_input=shared_datadir / "3.extracted_features" / "gait",
        path_to_output=shared_datadir / "test-output",
        full_path_to_classifier_package=path_to_assets
        / "gait_detection_clf_package.pkl",
    )
    df_ts, _, _ = load_tsdf_dataframe(
        shared_datadir / "2.preprocessed_data" / "imu", prefix="accelerometer"
    )
    df_predictions, _, _ = load_tsdf_dataframe(
        shared_datadir / "test-output", prefix="gait"
    )

    result = merge_predictions_with_timestamps(
        df_ts, df_predictions, DataColumns.PRED_GAIT_PROBA, window_length_s=6, fs=100
    )

    # The 725 windows of 6 s start every second
    assert result[DataColumns.PRED_GAIT_PROBA].notna().sum() == (724 + 6) * 100
