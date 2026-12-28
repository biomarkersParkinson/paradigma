import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import find_peaks

import paradigma.pipelines.gait_pipeline as gait_pipeline
from paradigma.config import GaitConfig, IMUConfig
from paradigma.constants import DataColumns
from paradigma.feature_extraction import (
    compute_angle,
    compute_range_of_motion,
    extract_angle_extremes,
    pca_transform_gyroscope,
    remove_moving_average_angle,
)
from paradigma.orchestrator import run_paradigma
from paradigma.util import aggregate_parameter

try:
    from conftest import compare_data

    from paradigma.testing import (
        extract_gait_features_io,
    )

    HAS_TESTING_UTILS = True
except ImportError:
    HAS_TESTING_UTILS = False


FS = 100
# Mirrors the peak prominence hard-coded in extract_angle_extremes
PEAK_PROMINENCE_DEG = 2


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


def test_gait_aggregation_metadata_alignment():
    """Test that gait aggregation output contains aligned metadata."""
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

        gait_aggregations = results["aggregations"]["gait"]
        assert "metadata" in gait_aggregations
        assert "filtered" in gait_aggregations
        assert "unfiltered" in gait_aggregations

        metadata = gait_aggregations["metadata"]
        expected_keys = {
            "nr_gait_segments",
            "nr_filtered_gait_segments",
            "nr_arm_swings",
            "nr_filtered_arm_swings",
            "gait_duration_s",
            "filtered_gait_duration_s",
            "hours_of_gait_data",
            "hours_of_filtered_gait_data",
        }
        assert expected_keys.issubset(metadata.keys())

        assert metadata["nr_arm_swings"] == len(
            results["quantifications"]["gait"]["unfiltered"]
        )
        assert metadata["nr_filtered_arm_swings"] == len(
            results["quantifications"]["gait"]["filtered"]
        )
        assert metadata["gait_duration_s"] >= metadata["filtered_gait_duration_s"]
        assert metadata["filtered_gait_duration_s"] >= 0
        assert metadata["hours_of_gait_data"] >= metadata["hours_of_filtered_gait_data"]
        assert metadata["hours_of_gait_data"] == pytest.approx(
            metadata["gait_duration_s"] / 3600
        )
        assert metadata["hours_of_filtered_gait_data"] == pytest.approx(
            metadata["filtered_gait_duration_s"] / 3600
        )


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


# Boundary tolerance, so a window [start, end) on the sample grid is exact
WINDOW_EDGE_TOL_S = 1e-9

# Gap pairs remove zero net velocity and end at sine phase 0 or 0.5
INNER_GAPS_S = [((5.25, 6.0), (12.25, 12.5)), ((4.6, 5.0), (14.1, 14.5))]


def compute_rom(df, **kwargs):
    return gait_pipeline.quantify_arm_swing(df, **kwargs)[0][
        DataColumns.RANGE_OF_MOTION
    ]


def create_sine_arm_swing_data(gaps_s=(), fs=100, duration_s=20, amplitude=100.0):
    """1 Hz sine angular velocity with the samples in each [start, end) removed."""
    time = np.arange(0, duration_s, 1 / fs)
    for start, end in gaps_s:
        time = time[
            (time < start - WINDOW_EDGE_TOL_S) | (time >= end - WINDOW_EDGE_TOL_S)
        ]
    return pd.DataFrame(
        {
            DataColumns.TIME: time,
            DataColumns.GYROSCOPE_Y: amplitude * np.sin(2 * np.pi * time),
            DataColumns.GYROSCOPE_Z: np.zeros_like(time),
        }
    )


@pytest.mark.parametrize("gaps_s", INNER_GAPS_S)
def test_arm_swing_gap_inside_segment_yields_no_swing_across_the_gap(gaps_s):
    fs = FS
    df_no_gap = create_sine_arm_swing_data(fs=fs)
    df_gap = create_sine_arm_swing_data(gaps_s=gaps_s, fs=fs)

    rom_no_gap = compute_rom(df_no_gap, fs=fs, filtered=False)
    df_params, segment_meta = gait_pipeline.quantify_arm_swing(
        df_gap, fs=fs, filtered=False
    )
    rom_gap = df_params[DataColumns.RANGE_OF_MOTION]

    # The gaps are shorter than max_segment_gap_s, so it stays one segment
    assert list(segment_meta["per_segment"]) == [1]
    assert segment_meta["per_segment"][1]["duration_s"] == len(df_gap) / fs
    assert (df_params[DataColumns.GAIT_SEGMENT_NR] == 1).all()
    # A swing across a gap includes a false angle step, so it is too large
    assert rom_gap.max() <= rom_no_gap.max() + 0.5
    assert np.median(rom_gap) == pytest.approx(np.median(rom_no_gap), abs=0.1)
    # Detrending near a piece end lowers the RoM of the swing there a little
    assert rom_gap.min() >= np.median(rom_no_gap) - 3.5


def mark_other_arm_activity(df, gaps_s, burst_amplitude=0.0):
    """Label each [start, end) as other arm activity and add a 3 Hz burst there."""
    df = df.copy()
    time = df[DataColumns.TIME]
    in_gap = np.zeros(len(df), dtype=bool)
    for start, end in gaps_s:
        in_gap |= (time >= start - WINDOW_EDGE_TOL_S) & (time < end - WINDOW_EDGE_TOL_S)
    df[DataColumns.PRED_NO_OTHER_ARM_ACTIVITY] = (~in_gap).astype(int)
    df.loc[in_gap, DataColumns.GYROSCOPE_Y] += burst_amplitude * np.sin(
        2 * np.pi * 3 * time[in_gap]
    )
    return df


@pytest.mark.parametrize("gaps_s", INNER_GAPS_S)
def test_filtered_arm_swing_detrends_across_other_arm_activity(gaps_s):
    fs = FS
    df_no_gap = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), ())
    df_gap = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), gaps_s)

    rom_no_gap = compute_rom(df_no_gap, fs=fs)
    df_params, segment_meta = gait_pipeline.quantify_arm_swing(df_gap, fs=fs)
    rom_gap = df_params[DataColumns.RANGE_OF_MOTION]

    assert list(segment_meta["per_segment"]) == [1]
    assert len(rom_gap) < len(rom_no_gap)
    # Two-sided detrending keeps the full RoM next to other arm activity
    assert rom_gap.min() >= np.median(rom_no_gap) - 0.5
    assert rom_gap.max() <= rom_no_gap.max() + 0.5


@pytest.mark.parametrize("gaps_s", INNER_GAPS_S)
def test_filtered_arm_swing_ignores_peaks_inside_other_arm_activity(gaps_s):
    fs = FS
    df_clean = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), gaps_s)
    df_burst = mark_other_arm_activity(
        create_sine_arm_swing_data(fs=fs), gaps_s, burst_amplitude=300.0
    )

    rom_clean = compute_rom(df_clean, fs=fs)
    rom_burst = compute_rom(df_burst, fs=fs)

    # The burst leaves a net rotation, so the swing at each gap edge may change
    assert rom_burst.max() <= rom_clean.max() + 0.5
    assert len(rom_burst) >= len(rom_clean) - 2 * len(gaps_s)
    assert rom_burst.min() >= np.median(rom_clean) - 1.5


@pytest.mark.parametrize("gaps_s", INNER_GAPS_S)
def test_filtered_arm_swing_net_rotation_changes_only_swings_at_gap_edges(gaps_s):
    fs = FS
    df_clean = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), gaps_s)
    df_rotation = df_clean.copy()
    in_gap = df_rotation[DataColumns.PRED_NO_OTHER_ARM_ACTIVITY] == 0
    df_rotation.loc[in_gap, DataColumns.GYROSCOPE_Y] += 100.0

    rom_clean = compute_rom(df_clean, fs=fs)
    rom_rotation = compute_rom(df_rotation, fs=fs)

    # The moving average reaches only 0.5 s into the kept samples
    changed = (rom_rotation - np.median(rom_clean)).abs() > 0.5
    assert changed.sum() <= 2 * len(gaps_s)
    assert len(rom_rotation) >= len(rom_clean) - 2 * len(gaps_s)
    assert np.median(rom_rotation) == pytest.approx(np.median(rom_clean), abs=0.1)


@pytest.mark.parametrize("fs", [100, 50, 25])
@pytest.mark.parametrize("gaps_s", [((5.0, 6.6),), ((0.0, 1.6), (18.4, 20.0))])
def test_filtered_arm_swing_detrends_two_sided_at_filtered_segment_edges(gaps_s, fs):
    df_no_gap = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), ())
    df_gap = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), gaps_s)

    rom_no_gap = compute_rom(df_no_gap, fs=fs)
    rom_gap = compute_rom(df_gap, fs=fs)

    # The reference's lowest swing is at the recording start, one-sided anyway
    assert rom_gap.min() >= rom_no_gap.min() - 0.5


def test_filtered_arm_swing_never_bridges_missing_samples():
    fs = FS
    df_full = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), ())
    # Missing samples inside other arm activity and inside kept gait
    df = mark_other_arm_activity(
        create_sine_arm_swing_data(gaps_s=((5.3, 5.7), (10.25, 11.0)), fs=fs),
        ((5.0, 6.0),),
    )

    rom_full = compute_rom(df_full, fs=fs)
    rom = compute_rom(df, fs=fs)

    assert rom.max() <= rom_full.max() + 0.5
    assert rom.min() >= np.median(rom_full) - 3.5


def test_filtered_arm_swing_segment_numbers_and_metadata():
    fs = FS
    # Quantified: 0-2 s, 15-17 s and 20-40 s; 4-5 s is too short
    df = mark_other_arm_activity(
        create_sine_arm_swing_data(gaps_s=((10.0, 15.0),), fs=fs, duration_s=40),
        ((2.0, 4.0), (5.0, 10.0), (17.0, 20.0)),
    )
    df[DataColumns.DATA_SEGMENT_NR] = np.where(df[DataColumns.TIME] < 15, 1, 2)

    df_params, segment_meta = gait_pipeline.quantify_arm_swing(df, fs=fs)

    per_segment = segment_meta["per_segment"]
    assert [type(nr) for nr in per_segment] == [int, int, int]
    assert json.dumps(segment_meta)  # metadata must be JSON-serialisable
    assert list(per_segment) == [1, 2, 3]
    assert [m["duration_s"] for m in per_segment.values()] == [2.0, 2.0, 20.0]
    assert [m["unfiltered_duration_s"] for m in per_segment.values()] == [
        10.0,
        25.0,
        25.0,
    ]
    assert [m["segment_categories"] for m in per_segment.values()] == [
        ["0_20"],
        ["20_inf"],
        ["20_inf"],
    ]
    assert [m["start_s"] for m in per_segment.values()] == pytest.approx(
        [0.0, 15.0, 20.0]
    )
    assert [m["end_s"] for m in per_segment.values()] == pytest.approx(
        [2.0, 17.0, 40.0]
    )
    assert segment_meta["combined"]["duration_s"] == 24.0
    data_segment_nrs = df_params.groupby(DataColumns.GAIT_SEGMENT_NR)[
        DataColumns.DATA_SEGMENT_NR
    ].first()
    assert data_segment_nrs.to_dict() == {1: 1, 2: 2, 3: 2}


@pytest.mark.parametrize("missing_samples", [True, False])
def test_no_swing_spans_other_arm_activity_or_missing_samples(missing_samples):
    fs = FS
    time = np.round(np.arange(0, 2, 1 / fs), 6)
    in_gap = (time >= 1.0) & (time < 1.1)
    # Maximum at 0.5 s and minimum at 1.5 s: one extremum on each side
    angle = 20 * np.sin(np.pi * time)
    if missing_samples:
        time, angle = time[~in_gap], angle[~in_gap]
        rows = np.arange(len(time))
    else:
        rows = np.flatnonzero(~in_gap)

    rom_runs, pav_runs = gait_pipeline.quantify_swings_per_run(
        rows=rows, time_array=time, angle_array=angle, velocity_array=angle, fs=fs
    )

    assert rom_runs == []
    assert pav_runs == []


def test_filtered_arm_swing_fits_pca_on_kept_samples_only():
    fs = FS
    gaps_s = ((5.0, 9.0), (12.0, 16.0))
    df_clean = mark_other_arm_activity(create_sine_arm_swing_data(fs=fs), gaps_s)
    df_other_axis = df_clean.copy()
    in_gap = df_other_axis[DataColumns.PRED_NO_OTHER_ARM_ACTIVITY] == 0
    time = df_other_axis[DataColumns.TIME]
    df_other_axis.loc[in_gap, DataColumns.GYROSCOPE_Z] = 1000.0 * np.sin(
        2 * np.pi * time[in_gap]
    )

    rom_clean = compute_rom(df_clean, fs=fs)
    rom_other_axis = compute_rom(df_other_axis, fs=fs)

    # Other arm activity on another axis must not turn the swing axis
    assert np.median(rom_other_axis) == pytest.approx(np.median(rom_clean), abs=0.1)


def test_pca_is_fitted_on_fit_mask_rows_only():
    time = np.arange(0, 10, 0.01)
    df = pd.DataFrame({"y": 100 * np.sin(2 * np.pi * time), "z": np.zeros_like(time)})
    fit_mask = time < 8
    df.loc[~fit_mask, "z"] = 500.0

    velocity = pca_transform_gyroscope(df, "y", "z", fit_mask=fit_mask)

    # The first component stays on the y-axis, the axis of the fitted rows
    assert np.abs(velocity[fit_mask]) == pytest.approx(
        np.abs(df.loc[fit_mask, "y"].to_numpy()), abs=1e-6
    )


def _rom_from_velocity(velocity, fs=FS):
    time = np.arange(len(velocity)) / fs
    angle = compute_angle(time, velocity)
    angle = np.asarray(remove_moving_average_angle(angle, fs))
    extrema, _, _ = extract_angle_extremes(angle, fs)
    return compute_range_of_motion(angle, extrema), extrema


def _random_swing_signals(n_signals=300):
    rng = np.random.default_rng(0)
    for _ in range(n_signals):
        n = int(rng.integers(300, 3000))
        x = np.cumsum(rng.normal(0, 1, n))
        x = x - np.convolve(x, np.ones(101) / 101, mode="same")
        yield 10 * x + 20 * np.sin(
            2 * np.pi * rng.uniform(0.6, 1.4) * np.arange(n) / FS
            + rng.uniform(0, 2 * np.pi)
        )


def _assert_kept_extrema_are_most_extreme_candidates(x, extrema, minima):
    """Each kept extremum beats every same-type candidate between its kept
    neighbours, so merging never keeps the weaker of two peaks."""
    peak_kwargs = {
        "distance": FS / gait_pipeline.MAX_ARM_SWING_FREQUENCY_HZ,
        "prominence": PEAK_PROMINENCE_DEG,
    }
    bounds = [-1, *extrema, len(x)]
    for k, e in enumerate(extrema, start=1):
        signal = -x if e in minima else x
        candidates = find_peaks(signal, **peak_kwargs)[0]
        between = candidates[
            (candidates > bounds[k - 1]) & (candidates < bounds[k + 1])
        ]
        assert signal[e] >= signal[between].max()


@pytest.mark.parametrize("phase", [0.0, np.pi / 4, np.pi / 2, np.pi])
def test_range_of_motion_independent_of_start_phase(phase):
    """A 1 Hz swing with a true 40 deg range gives ~40 deg at every start phase."""
    t = np.arange(0, 20, 1 / FS)
    amplitude = 20.0  # half range, so the true range of motion is 40 deg
    angle_true = amplitude * np.sin(2 * np.pi * 1.0 * t + phase)
    velocity = np.gradient(angle_true, 1 / FS)

    rom, extrema = _rom_from_velocity(velocity)

    # Ignore the first and last swing, where the moving average is truncated
    assert np.median(rom[1:-1]) == pytest.approx(40.0, abs=1.5)
    # One extreme per half cycle: ~2 per second over 20 s
    assert len(extrema) == pytest.approx(40, abs=2)


def test_extrema_alternate_between_minima_and_maxima():
    for x in _random_swing_signals():
        extrema, minima, _ = extract_angle_extremes(x, FS)
        minima = set(minima)
        is_min = [e in minima for e in extrema]
        assert all(a != b for a, b in zip(is_min, is_min[1:]))


def test_kept_extrema_are_the_most_extreme_candidates():
    for x in _random_swing_signals():
        extrema, minima, _ = extract_angle_extremes(x, FS)
        _assert_kept_extrema_are_most_extreme_candidates(x, extrema, set(minima))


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


def test_std_and_cov_use_sample_standard_deviation():
    values = np.array([10.0, 20.0, 30.0])

    assert aggregate_parameter(values, "std") == pytest.approx(10.0)
    assert aggregate_parameter(values, "cov") == pytest.approx(0.5)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("aggregate", ["std", "cov"])
@pytest.mark.parametrize("values", [[], [42.0]], ids=["no_values", "one_value"])
def test_std_and_cov_are_nan_for_fewer_than_two_values(values, aggregate):
    assert np.isnan(aggregate_parameter(np.array(values), aggregate))


def test_cov_is_nan_when_mean_is_zero():
    assert np.isnan(aggregate_parameter(np.array([-1.0, 1.0]), "cov"))


@pytest.mark.filterwarnings("error")
def test_one_swing_segment_is_excluded_from_std_and_cov_across_segments():
    df_arm_swing_params = pd.DataFrame(
        {
            DataColumns.GAIT_SEGMENT_NR: [1, 1, 1, 2],
            DataColumns.RANGE_OF_MOTION: [10.0, 20.0, 30.0, 50.0],
            DataColumns.PEAK_VELOCITY: [100.0, 200.0, 300.0, 500.0],
        }
    )
    segment_meta = {"per_segment": {1: {"duration_s": 20}, 2: {"duration_s": 20}}}

    results = gait_pipeline.aggregate_arm_swing_params(
        df_arm_swing_params,
        segment_meta,
        gait_segment_categories=[(0, np.inf)],
        aggregates=["std", "cov"],
    )["0_inf"]

    assert results["median_std_range_of_motion"] == pytest.approx(10.0)
    assert results["mean_std_range_of_motion"] == pytest.approx(10.0)
    assert results["median_cov_range_of_motion"] == pytest.approx(0.5)
    assert results["mean_cov_peak_velocity"] == pytest.approx(0.5)
