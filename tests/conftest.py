from pathlib import Path

import numpy as np
import pandas as pd
import tsdf

from paradigma.config import GaitConfig, IMUConfig
from paradigma.constants import DataColumns

# Tolerance for the np.allclose function
# Relaxed tolerances for preprocessing operations which involve filtering and resampling
tolerance: float = 1e-5  # Relative tolerance
abs_tol: float = 1e-6  # Absolute tolerance


def compare_data(
    reference_dir: Path, tested_dir: Path, binaries_pairs: list[tuple[str, str]]
):
    """
    This function is used to evaluate the output of a notebook.
    It evaluates it by comparing the output to a reference output.

    Parameters
    ----------
    reference_dir : Path
        The path to the reference data.
    tested_dir : Path
        The name of the output directory.
    binaries_pairs : list[tuple[str, str]]
        The list of pairs of metadata and binary files to compare.
    """
    for metadata, binary in binaries_pairs:

        # load the reference data
        reference_metadata = tsdf.load_metadata_from_path(reference_dir / metadata)
        ref_metadata_values = reference_metadata[binary]
        ref_data = tsdf.load_ndarray_from_binary(ref_metadata_values)
        # load the generated data

        tested_metadata = tsdf.load_metadata_from_path(tested_dir / metadata)
        tested_metadata_values = tested_metadata[binary]
        tested_data = tsdf.load_ndarray_from_binary(tested_metadata_values)

        print(tested_data.shape, ref_data.shape)

        # Allow small differences in length due to edge effects in resampling/filtering
        # Compare shapes allowing up to 0.5% difference in length
        shape_diff_pct = abs(len(tested_data) - len(ref_data)) / len(ref_data) * 100
        assert shape_diff_pct < 0.5, (
            f"Shape difference too large: {shape_diff_pct:.2f}% "
            f"(tested: {len(tested_data)}, ref: {len(ref_data)})"
        )

        # Compare overlapping data
        min_len = min(len(tested_data), len(ref_data))
        assert np.allclose(
            tested_data[:min_len], ref_data[:min_len], rtol=tolerance, atol=abs_tol
        ), f"Data values differ beyond tolerance (rtol={tolerance}, atol={abs_tol})"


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
