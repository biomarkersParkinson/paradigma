"""
Tests for orchestrator run_steps and return_intermediate parameters.

These tests verify that:
1. run_steps parameter correctly controls which pipeline steps execute
2. Parameter validation rejects invalid combinations
3. Steps execute in correct order
4. Error handling works correctly
"""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paradigma.constants import DataColumns
from paradigma.orchestrator import run_paradigma


def create_test_imu_data(duration_seconds=60, n_files=1):
    """Create simple test IMU data for gait analysis."""
    n_samples = int(duration_seconds * 100.0)  # 100 Hz
    time = np.linspace(0, duration_seconds, n_samples)

    # Simple IMU data
    acc_x = 0.2 * np.sin(2 * np.pi * 1.5 * time) + 0.1 * np.random.random(n_samples)
    acc_y = 0.2 * np.cos(2 * np.pi * 1.5 * time) + 0.1 * np.random.random(n_samples)
    acc_z = 9.8 + 0.2 * np.random.random(n_samples)

    gyro_x = 0.1 * np.sin(2 * np.pi * 2 * time) + 0.05 * np.random.random(n_samples)
    gyro_y = 0.1 * np.cos(2 * np.pi * 2 * time) + 0.05 * np.random.random(n_samples)
    gyro_z = 0.05 * np.random.random(n_samples)

    df = pd.DataFrame(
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

    if n_files == 1:
        return df
    else:
        return {f"file_{i}": df.copy() for i in range(1, n_files + 1)}


class TestRunStepsValidation:
    """Test run_steps parameter validation in orchestrator."""

    def test_run_steps_all_string(self):
        """Test that run_steps='all' executes all steps."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            result = run_paradigma(
                dfs=df,
                watch_side="left",
                pipelines="gait",
                output_dir=temp_dir,
                skip_preparation=True,
                run_steps="all",
            )

            # Should have quantifications and aggregations
            assert "quantifications" in result
            assert "aggregations" in result
            assert "errors" in result
            # Should complete without errors (data might not have gait, but processing
            # should work)
            assert isinstance(result["errors"], list)

    def test_run_steps_full_pipeline(self):
        """Test full pipeline: preprocessing, classification, quantification."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            result = run_paradigma(
                dfs=df,
                watch_side="left",
                pipelines="gait",
                output_dir=temp_dir,
                skip_preparation=True,
                run_steps=["preprocessing", "classification", "quantification"],
            )

            # Should have quantifications
            assert "quantifications" in result
            assert "gait" in result["quantifications"]

    def test_run_steps_invalid_skips_intermediate(self):
        """Test that skipping intermediate steps raises error."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Cannot skip 'classification' and go straight to 'quantification'
            with pytest.raises(ValueError, match="requires.*but they are not"):
                run_paradigma(
                    dfs=df,
                    watch_side="left",
                    pipelines="gait",
                    output_dir=temp_dir,
                    skip_preparation=True,
                    run_steps=[
                        "preprocessing",
                        "quantification",
                    ],  # Missing 'classification'
                )

    def test_run_steps_invalid_order(self):
        """Test that steps must be in correct order."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Steps must be in order
            with pytest.raises(ValueError, match="Steps must be in order"):
                run_paradigma(
                    dfs=df,
                    watch_side="left",
                    pipelines="gait",
                    output_dir=temp_dir,
                    skip_preparation=True,
                    run_steps=["quantification", "preprocessing"],
                )

    def test_run_steps_invalid_step_name(self):
        """Test that invalid step names raise error."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            with pytest.raises(ValueError, match="Invalid steps in run_steps"):
                run_paradigma(
                    dfs=df,
                    watch_side="left",
                    pipelines="gait",
                    output_dir=temp_dir,
                    skip_preparation=True,
                    run_steps=["preprocessing", "invalid_step"],
                )

    def test_run_steps_invalid_string(self):
        """Test that invalid run_steps string is rejected."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            with pytest.raises(ValueError, match="Invalid run_steps value"):
                run_paradigma(
                    dfs=df,
                    watch_side="left",
                    pipelines="gait",
                    output_dir=temp_dir,
                    skip_preparation=True,
                    run_steps="invalid_string",
                )


class TestReturnIntermediateValidation:
    """Test return_intermediate parameter validation."""

    def test_return_intermediate_subset_of_run_steps(self):
        """Test that return_intermediate must be subset of run_steps."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Cannot return 'quantification' if not in run_steps
            with pytest.raises(
                ValueError, match="return_intermediate steps.*are not in run_steps"
            ):
                run_paradigma(
                    dfs=df,
                    watch_side="left",
                    pipelines="gait",
                    output_dir=temp_dir,
                    skip_preparation=True,
                    run_steps=["preprocessing"],
                    return_intermediate=["quantification"],  # Not in run_steps
                )

    def test_return_intermediate_valid_subset(self):
        """Test that return_intermediate works when subset of run_steps."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            # This should work - preprocessing is in run_steps
            result = run_paradigma(
                dfs=df,
                watch_side="left",
                pipelines="gait",
                output_dir=temp_dir,
                skip_preparation=True,
                run_steps=["preprocessing", "classification", "quantification"],
                return_intermediate=["quantification"],  # Valid subset
            )

            assert "errors" in result
            assert result["errors"] == []


class TestSaveIntermediateValidation:
    """Test save_intermediate parameter validation."""

    def test_save_intermediate_subset_of_run_steps(self):
        """Test that save_intermediate must be subset of run_steps."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Cannot save 'quantification' if not in run_steps
            with pytest.raises(
                ValueError, match="save_intermediate steps.*are not in run_steps"
            ):
                run_paradigma(
                    dfs=df,
                    watch_side="left",
                    pipelines="gait",
                    output_dir=temp_dir,
                    skip_preparation=True,
                    run_steps=["preprocessing"],
                    save_intermediate=["quantification"],  # Not in run_steps
                )


class TestParallelProcessingWorkflow:
    """Test parallel processing workflows using run_steps."""

    def test_full_pipeline_execution(self):
        """Test full pipeline execution with all steps."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            result = run_paradigma(
                dfs=df,
                watch_side="left",
                pipelines="gait",
                output_dir=temp_dir,
                skip_preparation=True,
                run_steps=["preprocessing", "classification", "quantification"],
            )

            # Should complete successfully
            assert "quantifications" in result
            assert "aggregations" in result
            assert isinstance(result["errors"], list)


class TestErrorHandling:
    """Test error handling with run_steps."""

    def test_return_intermediate_validation_error(self):
        """Test that return_intermediate validation works."""
        df = create_test_imu_data(duration_seconds=30)

        with tempfile.TemporaryDirectory() as temp_dir:
            with pytest.raises(
                ValueError, match="return_intermediate steps.*are not in run_steps"
            ):
                run_paradigma(
                    dfs=df,
                    watch_side="left",
                    pipelines="gait",
                    output_dir=temp_dir,
                    skip_preparation=True,
                    run_steps=["preprocessing"],
                    return_intermediate=["quantification"],  # Not in run_steps
                )


class TestLoggingCleanup:
    """Test run_paradigma log handler cleanup and log level restoration."""

    def test_file_handler_removed_and_closed_on_exception(self, tmp_path: Path):
        """Failed runs must not leak open FileHandlers on the paradigma logger."""
        package_logger = logging.getLogger("paradigma")
        initial_handlers = list(package_logger.handlers)
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        for i in (1, 2):
            out_dir = tmp_path / f"failed_{i}"
            with pytest.raises(ValueError, match="No data files found"):
                run_paradigma(
                    data_path=empty_dir,
                    pipelines="tremor",
                    output_dir=out_dir,
                )
            assert list(package_logger.handlers) == initial_handlers

        marker = "message after failed runs"
        package_logger.info(marker)
        for i in (1, 2):
            log_files = list((tmp_path / f"failed_{i}").glob("*.log"))
            assert len(log_files) == 1
            assert marker not in log_files[0].read_text(encoding="utf-8")

    def test_caller_file_handler_preserved_on_success_and_exception(
        self, tmp_path: Path
    ):
        """run_paradigma must leave caller-owned FileHandlers attached and open."""
        package_logger = logging.getLogger("paradigma")
        caller_log = tmp_path / "caller.log"
        own_handler = logging.FileHandler(caller_log)
        package_logger.addHandler(own_handler)
        try:
            df = create_test_imu_data(duration_seconds=30)
            run_paradigma(
                dfs=df,
                pipelines="tremor",
                output_dir=tmp_path / "ok",
                skip_preparation=True,
            )
            assert own_handler in package_logger.handlers
            assert own_handler.stream is not None
            assert (
                sum(isinstance(h, logging.FileHandler) for h in package_logger.handlers)
                == 1
            )

            empty_dir = tmp_path / "empty"
            empty_dir.mkdir()
            with pytest.raises(ValueError, match="No data files found"):
                run_paradigma(
                    data_path=empty_dir,
                    pipelines="tremor",
                    output_dir=tmp_path / "failed",
                )
            assert own_handler in package_logger.handlers
            assert own_handler.stream is not None

            post_msg = "caller handler still writes"
            package_logger.warning(post_msg)
            own_handler.flush()
            assert post_msg in caller_log.read_text(encoding="utf-8")
        finally:
            package_logger.removeHandler(own_handler)
            own_handler.close()

    @pytest.mark.parametrize("initial_level", [logging.NOTSET, logging.WARNING])
    def test_package_logger_level_restored(self, tmp_path: Path, initial_level: int):
        """Restore package logger level after success, run errors, and setup errors."""
        package_logger = logging.getLogger("paradigma")
        saved_level = package_logger.level
        package_logger.setLevel(initial_level)
        try:
            df = create_test_imu_data(duration_seconds=30)
            run_paradigma(
                dfs=df,
                pipelines="tremor",
                output_dir=tmp_path / "ok",
                skip_preparation=True,
                logging_level=logging.DEBUG,
            )
            assert package_logger.level == initial_level

            empty_dir = tmp_path / "empty"
            empty_dir.mkdir()
            with pytest.raises(ValueError, match="No data files found"):
                run_paradigma(
                    data_path=empty_dir,
                    pipelines="tremor",
                    output_dir=tmp_path / "failed",
                    logging_level=logging.DEBUG,
                )
            assert package_logger.level == initial_level

            # Setup error before FileHandler is attached (output_dir is a file)
            blocking_file = tmp_path / "not_a_dir"
            blocking_file.write_text("x", encoding="utf-8")
            with pytest.raises(OSError):
                run_paradigma(
                    data_path=empty_dir,
                    pipelines="tremor",
                    output_dir=blocking_file,
                    logging_level=logging.DEBUG,
                )
            assert package_logger.level == initial_level
        finally:
            package_logger.setLevel(saved_level)

    def test_custom_logger_preserves_package_level_and_cleans_file_handler(
        self, tmp_path: Path
    ):
        """Providing custom_logger leaves package level unchanged and cleans up file."""
        package_logger = logging.getLogger("paradigma")
        saved_level = package_logger.level
        initial_handlers = list(package_logger.handlers)
        custom_logger = logging.getLogger("test_custom_paradigma_logger")
        package_logger.setLevel(logging.WARNING)
        try:
            empty_dir = tmp_path / "empty"
            empty_dir.mkdir()
            with pytest.raises(ValueError, match="No data files found"):
                run_paradigma(
                    data_path=empty_dir,
                    pipelines="tremor",
                    output_dir=tmp_path / "custom_failed",
                    logging_level=logging.DEBUG,
                    custom_logger=custom_logger,
                )
            assert package_logger.level == logging.WARNING
            assert list(package_logger.handlers) == initial_handlers
        finally:
            package_logger.setLevel(saved_level)
