from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import compare_data, create_imu_data

from paradigma.config import IMUConfig, PPGConfig
from paradigma.constants import DataColumns
from paradigma.preprocessing import (
    preprocess_imu_data,
    preprocess_ppg_data,
    resample_data,
)
from paradigma.testing import preprocess_imu_data_io

# Mappings between the metadata and binary files
accelerometer_binaries_pairs: list[tuple[str, str]] = [
    ("accelerometer_meta.json", "accelerometer_values.bin"),
    ("accelerometer_meta.json", "accelerometer_time.bin"),
]
gyroscope_binaries_pairs: list[tuple[str, str]] = [
    ("gyroscope_meta.json", "gyroscope_values.bin"),
    ("gyroscope_meta.json", "gyroscope_time.bin"),
]
imu_binaries_pairs: list[tuple[str, str]] = (
    accelerometer_binaries_pairs + gyroscope_binaries_pairs
)


@pytest.mark.skip(
    reason="Reference data needs to be regenerated - preprocessing pipeline may "
    "have changed"
)
def test_1_imu_preprocessing_outputs(shared_datadir: Path):
    """
    This function is used to evaluate the output of the preprocessing function.
    It evaluates it by comparing the output to a reference output.
    """
    input_dir_name: str = "1.prepared_data"
    output_dir_name: str = "2.preprocessed_data"

    path_to_imu_input = shared_datadir / input_dir_name / "imu"
    path_to_reference_output = shared_datadir / output_dir_name / "imu"
    path_to_tested_output = path_to_reference_output / "test-output"

    config = IMUConfig()
    preprocess_imu_data_io(
        path_to_imu_input,
        path_to_tested_output,
        config,
        sensor="both",
        watch_side="left",
    )
    compare_data(path_to_reference_output, path_to_tested_output, imu_binaries_pairs)


FS = 100
GAP_START_S, GAP_END_S = 60.0, 70.0
IMU_COLUMNS = [
    DataColumns.ACCELEROMETER_X,
    DataColumns.ACCELEROMETER_Y,
    DataColumns.ACCELEROMETER_Z,
    DataColumns.GYROSCOPE_X,
    DataColumns.GYROSCOPE_Y,
    DataColumns.GYROSCOPE_Z,
]


def _make_recording(t: np.ndarray, columns: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({DataColumns.TIME: t})
    for col in columns:
        df[col] = rng.normal(size=len(t))
    return df


def _make_imu_recording_with_gap() -> pd.DataFrame:
    t = np.concatenate(
        [np.arange(0, GAP_START_S, 1 / FS), np.arange(GAP_END_S, 130, 1 / FS)]
    )
    return _make_recording(np.round(t, 6), IMU_COLUMNS)


def _split_into_two_data_segments(df: pd.DataFrame) -> None:
    gap_mid_s = (GAP_START_S + GAP_END_S) / 2
    df[DataColumns.DATA_SEGMENT_NR] = np.where(df[DataColumns.TIME] < gap_mid_s, 1, 2)


def _select_data_segment(df: pd.DataFrame, seg_nr: int) -> pd.DataFrame:
    df_seg = df[df[DataColumns.DATA_SEGMENT_NR] == seg_nr]
    return df_seg.drop(columns=DataColumns.DATA_SEGMENT_NR)


def _count_samples_inside_gap(df: pd.DataFrame) -> int:
    t = df[DataColumns.TIME]
    return int(((t > GAP_START_S) & (t < GAP_END_S)).sum())


def test_preprocess_imu_data_leaves_recording_gap_empty():
    df = _make_imu_recording_with_gap()
    _split_into_two_data_segments(df)

    df_out = preprocess_imu_data(df, IMUConfig(), sensor="both", watch_side="left")

    assert _count_samples_inside_gap(df_out) == 0
    assert df_out[DataColumns.DATA_SEGMENT_NR].unique().tolist() == [1, 2]


def test_preprocess_imu_data_treats_each_data_segment_as_a_separate_recording():
    df = _make_imu_recording_with_gap()
    _split_into_two_data_segments(df)

    df_out = preprocess_imu_data(df, IMUConfig(), sensor="both", watch_side="left")

    for seg_nr in (1, 2):
        expected = preprocess_imu_data(
            _select_data_segment(df, seg_nr),
            IMUConfig(),
            sensor="both",
            watch_side="left",
        )
        actual = df_out[df_out[DataColumns.DATA_SEGMENT_NR] == seg_nr]
        np.testing.assert_allclose(
            actual[expected.columns].to_numpy(), expected.to_numpy()
        )


def test_resample_data_splits_a_data_segment_at_a_recording_gap():
    df = _make_imu_recording_with_gap()
    df[DataColumns.DATA_SEGMENT_NR] = 1

    df_out, config = resample_data(
        df, IMUConfig(), values_column_names=IMU_COLUMNS, auto_segment=True
    )

    assert _count_samples_inside_gap(df_out) == 0
    assert df_out[DataColumns.DATA_SEGMENT_NR].unique().tolist() == [1, 2]
    assert config.sampling_frequency == FS


def test_resample_data_without_data_segments_still_rejects_a_recording_gap():
    df = _make_imu_recording_with_gap()

    with pytest.raises(ValueError, match="not contiguous"):
        resample_data(df, IMUConfig(), values_column_names=IMU_COLUMNS)


def test_preprocess_ppg_data_leaves_recording_gap_empty():
    ppg_config = PPGConfig()
    t = np.concatenate(
        [np.arange(0, GAP_START_S, 1 / 30), np.arange(GAP_END_S, 130, 1 / 30)]
    )
    df = _make_recording(np.round(t, 6), [ppg_config.ppg_colname])
    _split_into_two_data_segments(df)

    df_out, _ = preprocess_ppg_data(df, ppg_config)

    assert _count_samples_inside_gap(df_out) == 0
    assert df_out[DataColumns.DATA_SEGMENT_NR].unique().tolist() == [1, 2]


def test_preprocess_ppg_data_treats_each_data_segment_as_a_separate_recording():
    ppg_config, imu_config = PPGConfig(), IMUConfig()
    start_time = "2025-01-01T00:00:00Z"

    # Same first and last sample time for both sensors, so alignment trims nothing
    def two_segment_times(fs):
        segment = np.arange(round(59.9 * fs) + 1) / fs
        return np.round(np.concatenate([segment, segment + GAP_END_S]), 6)

    df_ppg = _make_recording(two_segment_times(30), [ppg_config.ppg_colname])
    df_acc = _make_recording(two_segment_times(FS), imu_config.accelerometer_colnames)
    for df in (df_ppg, df_acc):
        _split_into_two_data_segments(df)

    outputs = preprocess_ppg_data(
        df_ppg,
        ppg_config,
        start_time_ppg=start_time,
        df_acc=df_acc,
        imu_config=imu_config,
        start_time_imu=start_time,
    )

    for seg_nr in (1, 2):
        expected = preprocess_ppg_data(
            _select_data_segment(df_ppg, seg_nr),
            PPGConfig(),
            start_time_ppg=start_time,
            df_acc=_select_data_segment(df_acc, seg_nr),
            imu_config=IMUConfig(),
            start_time_imu=start_time,
        )
        for df_out, df_expected in zip(outputs, expected):
            actual = df_out[df_out[DataColumns.DATA_SEGMENT_NR] == seg_nr]
            np.testing.assert_allclose(
                actual[df_expected.columns].to_numpy(), df_expected.to_numpy()
            )


@pytest.mark.parametrize("has_data_segments", [False, True])
@pytest.mark.parametrize(
    ("resampling_frequency", "expected"),
    [
        pytest.param(None, [101, 99], id="detected_per_recording"),
        pytest.param(64, [64, 64], id="set_by_the_user"),
    ],
)
def test_resample_data_config_can_be_reused_for_the_next_recording(
    resampling_frequency, expected, has_data_segments
):
    config = IMUConfig()
    config.resampling_frequency = resampling_frequency

    for fs, expected_fs in zip((101, 99), expected):
        df = pd.DataFrame({DataColumns.TIME: np.arange(5 * fs) / fs, "x": 0.0})
        if has_data_segments:
            df[DataColumns.DATA_SEGMENT_NR] = 1
        df_resampled, _ = resample_data(df, config, auto_segment=has_data_segments)

        steps = np.diff(df_resampled[DataColumns.TIME])
        np.testing.assert_allclose(steps, 1 / expected_fs)
        assert config.sampling_frequency == expected_fs
        assert config.resampling_frequency == resampling_frequency


@pytest.mark.parametrize("sensor", ["accelerometer", "gyroscope", "both"])
def test_preprocess_imu_data_config_can_be_reused_for_the_next_recording(sensor):
    df = create_imu_data([5], []).drop(columns=IMUConfig().gravity_colnames)
    config = IMUConfig()

    df_first = preprocess_imu_data(df, config, sensor=sensor, watch_side="left")
    df_second = preprocess_imu_data(df, config, sensor=sensor, watch_side="left")

    pd.testing.assert_frame_equal(df_first, df_second)
