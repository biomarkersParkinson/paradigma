import logging
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d

from paradigma.config import IMUConfig, PPGConfig
from paradigma.constants import DataColumns
from paradigma.segmenting import discard_segments
from paradigma.util import invert_watch_side, round_detected_frequency

logger = logging.getLogger(__name__)


def resample_data(
    df: pd.DataFrame,
    config: IMUConfig | PPGConfig,
    values_column_names: list[str] | None = None,
    validate_contiguous: bool = True,
    auto_segment: bool = False,
    max_segment_gap_s: float = 1.5,
    min_segment_length_s: float = 1.5,
) -> tuple[pd.DataFrame, IMUConfig | PPGConfig]:
    """
    Unified resampling function with optional auto-segmentation for non-contiguous data.

    This function supports:
    - Automatic frequency detection or explicit specification
    - Contiguity validation with configurable tolerance
    - Automatic segmentation of non-contiguous data
    - Preservation of non-numeric columns

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing the sensor data.
    config : IMUConfig | PPGConfig
        ...
    values_column_names : List[str], optional
        Column names to resample. If None, auto-detects all numeric columns except time.
    validate_contiguous : bool, default True
        Whether to validate data contiguity. If False, gaps are silently interpolated.
    auto_segment : bool, default False
        If True, split the data into contiguous segments and resample each
        segment on its own, so no values are interpolated across a gap. A gap
        is a time step that differs from the sampling period by more than
        ``config.tolerance`` (3 sampling periods). Existing 'data_segment_nr'
        boundaries are kept. Adds or updates the 'data_segment_nr' column.
        If False and data is non-contiguous with validate_contiguous=True,
        raises ValueError.
    max_segment_gap_s : float, optional
        Ignored. Kept for backwards compatibility: auto_segment now splits at
        every gap.
    min_segment_length_s : float, optional
        Minimum segment length (seconds) to keep. Used when auto_segment=True.
        Defaults to IMUConfig.min_segment_length_s (1.5s).

    Returns
    -------
    tuple[pd.DataFrame, IMUConfig | PPGConfig]
        Resampled DataFrame and the config with the detected sampling
        frequency set. If auto_segment=True and the data has gaps or a
        'data_segment_nr' column, the DataFrame includes 'data_segment_nr'
        identifying each contiguous data segment.

    Raises
    ------
    ValueError
        - If time array is not strictly increasing
        - If time array is not contiguous and validate_contiguous=True
          and auto_segment=False
        - If no numeric columns found for resampling
        - If all segments are discarded due to min_segment_length_s

    Notes
    -----
    - Uses cubic interpolation for smooth resampling if there are enough points
    - Falls back to linear interpolation if only 2-3 points available
    - Non-numeric columns are preserved (first value copied to all rows)
    - Backwards compatible with both old resample_data signatures

    Examples
    --------
    # Resample to the detected sampling frequency
    config = IMUConfig()
    df_resampled, config = resample_data(df, config)

    # Resample selected columns to 100 Hz
    config = IMUConfig()
    config.resampling_frequency = 100
    df_resampled, config = resample_data(
        df, config, values_column_names=['accelerometer_x', 'accelerometer_y']
    )

    # Resample each contiguous segment on its own
    df_segmented, config = resample_data(
        df, IMUConfig(), auto_segment=True, min_segment_length_s=3.0
    )
    """
    df = df.copy()

    if config.time_colname not in df.columns:
        raise ValueError(f"Time column '{config.time_colname}' not found in DataFrame")

    # Detect or use provided column names
    if values_column_names is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        values_column_names = [
            col
            for col in numeric_columns
            if col != config.time_colname and col != DataColumns.DATA_SEGMENT_NR
        ]
        if not values_column_names:
            raise ValueError("No numeric columns found for resampling")
        logger.debug(f"Detected {len(values_column_names)} columns for resampling")

    # Detect or use provided sampling frequency
    time_abs_array = np.array(df[config.time_colname])
    time_diff = df[config.time_colname].diff().dropna()
    current_dt = time_diff.median()
    detected_sampling_frequency = round_detected_frequency(1.0 / current_dt)

    # Use internal method to set frequency and update dependent parameters
    config._set_sampling_frequency_detected(detected_sampling_frequency)
    logger.debug(f"Detected sampling frequency: {config.sampling_frequency} Hz")

    # Detect resampling frequency if not provided
    # Use the detected/provided sampling frequency to ensure uniform sampling without
    # upsampling
    if config.resampling_frequency is None:
        config.resampling_frequency = config.sampling_frequency
        logger.debug(
            f"resampling_frequency not specified. Using detected sampling "
            f"frequency of {config.resampling_frequency:.2f} Hz for uniform resampling."
        )
    elif config.resampling_frequency != config.sampling_frequency:
        logger.debug(
            f"Resampling detected sampling frequency "
            f"{config.sampling_frequency:.2f} Hz to "
            f"{config.resampling_frequency:.2f} Hz."
        )

    # Ensure time array is strictly increasing
    if not np.all(np.diff(time_abs_array) > 0):
        raise ValueError("Time array is not strictly increasing")

    # Check contiguity
    expected_interval = 1 / config.sampling_frequency
    timestamp_diffs = np.diff(time_abs_array)
    is_gap = np.abs(timestamp_diffs - expected_interval) > config.tolerance
    is_contiguous = not np.any(is_gap)
    has_data_segments = DataColumns.DATA_SEGMENT_NR in df.columns

    if not is_contiguous or (auto_segment and has_data_segments):
        if validate_contiguous and not auto_segment:
            raise ValueError(
                "Time array is not contiguous. To process each contiguous part "
                "separately, set split_by_gaps=True in run_paradigma (with "
                "skip_preparation=False), add a "
                f"'{DataColumns.DATA_SEGMENT_NR}' column before preprocessing, or "
                "set auto_segment=True in resample_data."
            )
        elif auto_segment:
            logger.info("Splitting data into contiguous segments...")

            # Split at every gap, so no segment is interpolated across one
            starts_segment = np.concatenate([[False], is_gap])
            if has_data_segments:
                segment_nrs = df[DataColumns.DATA_SEGMENT_NR].to_numpy()
                starts_segment[1:] |= segment_nrs[1:] != segment_nrs[:-1]
            df[DataColumns.DATA_SEGMENT_NR] = starts_segment.cumsum() + 1

            # Discard segments that are too short
            df = discard_segments(
                df=df,
                segment_nr_colname=DataColumns.DATA_SEGMENT_NR,
                min_segment_length_s=min_segment_length_s,
                fs=int(config.sampling_frequency),
                format="timestamps",
            )

            # Resample each segment independently
            resampled_segments = []
            segment_durations = []
            for seg_nr, seg_df in df.groupby(DataColumns.DATA_SEGMENT_NR, sort=False):
                seg_time = np.array(seg_df[config.time_colname])
                segment_durations.append(f"{seg_time[-1] - seg_time[0]:.1f}s")
                seg_values = np.array(seg_df[values_column_names])

                # Same time grid as the contiguous path below
                t_resampled = np.arange(
                    seg_time[0], seg_time[-1], 1 / config.resampling_frequency
                )

                interpolation_kind = "cubic" if len(seg_time) > 3 else "linear"
                interpolator = interp1d(
                    seg_time,
                    seg_values,
                    axis=0,
                    kind=interpolation_kind,
                    fill_value="extrapolate",
                )
                resampled_values = interpolator(t_resampled)

                # Create resampled segment DataFrame
                df_seg_resampled = pd.DataFrame(
                    resampled_values, columns=values_column_names
                )
                df_seg_resampled[config.time_colname] = t_resampled
                df_seg_resampled[DataColumns.DATA_SEGMENT_NR] = seg_nr

                # Copy non-numeric columns from first row of segment
                for column in seg_df.columns:
                    if (
                        column not in df_seg_resampled.columns
                        and column != DataColumns.DATA_SEGMENT_NR
                    ):
                        df_seg_resampled[column] = seg_df[column].iloc[0]

                resampled_segments.append(df_seg_resampled)

            logger.info(
                f"Created {len(resampled_segments)} segments: "
                f"{', '.join(segment_durations)}"
            )

            # Concatenate all segments
            df_resampled = pd.concat(resampled_segments, ignore_index=True)

            # Ensure correct column order
            resampled_columns = (
                [config.time_colname]
                + values_column_names
                + [DataColumns.DATA_SEGMENT_NR]
            )
            other_cols = [
                col for col in df_resampled.columns if col not in resampled_columns
            ]
            df_resampled = df_resampled[resampled_columns + other_cols]

            config._set_sampling_frequency_detected(config.resampling_frequency)

            logger.info(
                f"Resampled: {len(df)} -> {len(df_resampled)} rows at "
                f"{config.resampling_frequency} Hz"
            )

            return df_resampled, config

        elif not validate_contiguous:
            logger.warning(
                "Data is not contiguous but validation is disabled. "
                "Interpolating over gaps."
            )

    # Standard resampling for contiguous data (or when validation is disabled)
    values_array = np.array(df[values_column_names])

    # Resample the time data
    t_resampled = np.arange(
        time_abs_array[0], time_abs_array[-1], 1 / config.resampling_frequency
    )

    # Choose interpolation method
    interpolation_kind = "cubic" if len(time_abs_array) > 3 else "linear"
    interpolator = interp1d(
        time_abs_array,
        values_array,
        axis=0,
        kind=interpolation_kind,
        fill_value="extrapolate",
    )

    # Interpolate
    resampled_values = interpolator(t_resampled)

    # Create resampled DataFrame
    df_resampled = pd.DataFrame(resampled_values, columns=values_column_names)
    df_resampled[config.time_colname] = t_resampled

    # Return with correct column order
    resampled_columns = [config.time_colname] + values_column_names
    df_resampled = df_resampled[resampled_columns]

    # Update parameters based on current sampling frequency
    config._set_sampling_frequency_detected(config.resampling_frequency)

    logger.info(
        f"Resampled: {len(df)} -> {len(df_resampled)} rows at "
        f"{config.resampling_frequency} Hz"
    )

    return df_resampled, config


def butterworth_filter(
    data: np.ndarray,
    order: int,
    cutoff_frequency: float | list[float],
    passband: str,
    sampling_frequency: int,
):
    """
    Applies a Butterworth filter to 1D or 2D sensor data.

    This function applies a low-pass, high-pass, or band-pass Butterworth filter to the
    input data. The filter is designed using the specified order, cutoff frequency,
    and passband type. The function can handle both 1D and 2D data arrays.

    Parameters
    ----------
    data : np.ndarray
        The sensor data to be filtered. Can be 1D (e.g., a single signal) or 2D
        (e.g., multi-axis sensor data).
    order : int
        The order of the Butterworth filter. Higher values result in a steeper roll-off.
    cutoff_frequency : float or list of float
        The cutoff frequency (or frequencies) for the filter. For a low-pass
        or high-pass filter, this is a single float. For a band-pass filter,
        this should be a list of two floats, specifying the lower and upper
        cutoff frequencies.
    passband : str
        The type of passband to apply. Options are:
        - 'hp' : high-pass filter
        - 'lp' : low-pass filter
        - 'band' : band-pass filter
    sampling_frequency : int
        The sampling frequency of the data in Hz. This is used to normalize
        the cutoff frequency.

    Returns
    -------
    np.ndarray
        The filtered sensor data. The shape of the output is the same as the input data.

    Raises
    ------
    ValueError
        If the input data has more than two dimensions, or if an invalid
        passband is specified.

    Notes
    -----
    The function uses `scipy.signal.butter` to design the filter and
    `scipy.signal.sosfiltfilt` to apply it using second-order sections (SOS)
    to improve numerical stability.
    """
    # Design the filter using second-order sections (SOS)
    sos = signal.butter(
        N=order,
        Wn=cutoff_frequency,
        btype=passband,
        analog=False,
        fs=sampling_frequency,
        output="sos",
    )

    # Apply the filter to the data
    if data.ndim == 1:  # 1D data case
        return signal.sosfiltfilt(sos, data)
    elif data.ndim == 2:  # 2D data case
        return signal.sosfiltfilt(sos, data, axis=0)
    else:
        raise ValueError("Data must be either 1D or 2D.")


def butterworth_filter_per_segment(
    data: np.ndarray,
    segment_nrs: pd.Series | None,
    **filter_kwargs,
) -> np.ndarray:
    """
    Applies `butterworth_filter` to each contiguous data segment on its own,
    so the filter never runs across a recording gap.

    Parameters
    ----------
    data : np.ndarray
        The sensor data to be filtered, with rows in time order.
    segment_nrs : pd.Series or None
        The data segment number of each row. If None, `data` is filtered as
        one segment.
    **filter_kwargs
        Passed to `butterworth_filter`.

    Returns
    -------
    np.ndarray
        The filtered sensor data, with the same shape as `data`.
    """
    if segment_nrs is None:
        return butterworth_filter(data=data, **filter_kwargs)

    segment_starts = np.flatnonzero(np.diff(segment_nrs.to_numpy())) + 1
    return np.concatenate(
        [
            butterworth_filter(data=segment_data, **filter_kwargs)
            for segment_data in np.split(data, segment_starts)
        ]
    )


def preprocess_imu_data(
    df: pd.DataFrame,
    config: IMUConfig,
    sensor: str,
    watch_side: str | None = None,
) -> pd.DataFrame:
    """
    Preprocesses IMU data by resampling and applying filters.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame containing raw accelerometer and/or gyroscope data.
    config : IMUConfig
        Configuration object containing various settings, such as time column
        name, accelerometer and/or gyroscope columns, filter settings, and
        sampling frequency.
    sensor: str
        Name of the sensor data to be preprocessed. Must be one of:
        - "accelerometer": Preprocess accelerometer data only.
        - "gyroscope": Preprocess gyroscope data only.
        - "both": Preprocess both accelerometer and gyroscope data.
    watch_side: str, optional
        The gait pipeline requires information about the side of the watch
        where the data was collected. Must be one of:
        - "left": Data was collected from the left wrist.
        - "right": Data was collected from the right wrist.
        For the tremor pipeline, this parameter is not required.

    Returns
    -------
    pd.DataFrame
        The preprocessed accelerometer and or gyroscope data with the
        following transformations:
        - Resampled data at the specified frequency.
        - Filtered accelerometer data with high-pass and low-pass filtering
          applied.

    Notes
    -----
    - The function applies Butterworth filters to accelerometer data, both
      high-pass and low-pass.
    """
    # Make a copy to avoid SettingWithCopyWarning
    df = df.copy()

    # Extract sensor column
    if sensor == "accelerometer":
        values_colnames = config.accelerometer_colnames
    elif sensor == "gyroscope":
        values_colnames = config.gyroscope_colnames
    elif sensor == "both":
        values_colnames = config.accelerometer_colnames + config.gyroscope_colnames
    else:
        raise ("Sensor should be either accelerometer, gyroscope, or both")

    # Resample the data to the specified frequency
    df, config = resample_data(
        df=df,
        values_column_names=values_colnames,
        config=config,
        auto_segment=DataColumns.DATA_SEGMENT_NR in df.columns,
        min_segment_length_s=config.min_segment_length_s,
    )

    # Invert the IMU data if the watch was worn on the right wrist
    if watch_side in ["left", "right"]:
        df = invert_watch_side(df, watch_side, sensor)

    if sensor in ["accelerometer", "both"]:

        # Extract accelerometer data for filtering
        accel_data = df[config.accelerometer_colnames].values

        # Define filter configurations for high-pass and low-pass
        filter_renaming_configs = {
            "hp": {
                "result_columns": config.accelerometer_colnames,
                "replace_original": True,
            },
            "lp": {
                "result_columns": [
                    f"{col}_grav" for col in config.accelerometer_colnames
                ],
                "replace_original": False,
            },
        }

        # Apply filters in a loop
        for passband, filter_config in filter_renaming_configs.items():
            filtered_data = butterworth_filter_per_segment(
                data=accel_data,
                segment_nrs=df.get(DataColumns.DATA_SEGMENT_NR),
                order=config.filter_order,
                cutoff_frequency=config.lower_cutoff_frequency,
                passband=passband,
                sampling_frequency=config.sampling_frequency,
            )

            # Replace or add new columns based on configuration
            df[filter_config["result_columns"]] = filtered_data

        values_colnames += config.gravity_colnames

    # Preserve data_segment_nr column if it exists (needed for split_by_gaps)
    columns_to_keep = [config.time_colname, *values_colnames]
    if DataColumns.DATA_SEGMENT_NR in df.columns:
        columns_to_keep.append(DataColumns.DATA_SEGMENT_NR)

    df = df[columns_to_keep]

    return df


def preprocess_ppg_data(
    df_ppg: pd.DataFrame,
    ppg_config: PPGConfig,
    start_time_ppg: str | None = None,
    df_acc: pd.DataFrame | None = None,
    imu_config: IMUConfig | None = None,
    start_time_imu: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    This function preprocesses PPG and accelerometer data by resampling,
    filtering and aligning the data segments of both sensors (if applicable).
    Aligning is done using the extract_overlapping_segments function which is
    based on the provided start times of the PPG and IMU data and returns
    only the data points where both signals overlap in time. The remaining
    data points are discarded.
    After alignment, the function resamples the data to the specified
    frequency and applies Butterworth filters to both PPG and accelerometer
    data (if applicable).
    The output is two DataFrames: one for the preprocessed PPG data and
    another for the preprocessed accelerometer data (if provided, otherwise
    return is None).

    Parameters
    ----------
    df_ppg : pd.DataFrame
        DataFrame containing PPG data.
    ppg_config : PPGPreprocessingConfig
        Configuration object for PPG preprocessing.
    start_time_ppg : str
        iso8601 formatted start time of the PPG data.
    df_acc : pd.DataFrame
        DataFrame containing accelerometer from IMU data.
    imu_config : IMUPreprocessingConfig
        Configuration object for IMU preprocessing.
    start_time_imu : str
        iso8601 formatted start time of the IMU data.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame | None]
        A tuple containing two DataFrames:
        - Preprocessed PPG data with the following transformations:
            - Resampled data at the specified frequency.
            - Filtered PPG data with bandpass filtering applied.
        - Preprocessed accelerometer data (if provided, otherwise return is
          None) with the following transformations:
            - Resampled data at the specified frequency.
            - Filtered accelerometer data with high-pass and low-pass
              filtering applied.

    Notes
    -----
    - If accelerometer data or IMU configuration is not provided, the
      function only preprocesses PPG data.
    - The function applies Butterworth filters to PPG and accelerometer
      (if applicable) data, both high-pass and low-pass.

    """
    # Make copies to avoid SettingWithCopyWarning
    df_ppg = df_ppg.copy()
    if df_acc is not None:
        df_acc = df_acc.copy()

    if df_acc is not None and imu_config is not None:
        # Extract overlapping segments
        df_ppg_overlapping, df_acc_overlapping = extract_overlapping_segments(
            df_ppg=df_ppg,
            df_acc=df_acc,
            time_colname_ppg=ppg_config.time_colname,
            time_colname_imu=imu_config.time_colname,
            start_time_ppg=start_time_ppg,
            start_time_acc=start_time_imu,
        )

        # Resample accelerometer data
        df_acc_proc, imu_config = resample_data(
            df=df_acc_overlapping,
            values_column_names=list(imu_config.d_channels_accelerometer.keys()),
            config=imu_config,
            auto_segment=DataColumns.DATA_SEGMENT_NR in df_acc_overlapping.columns,
            min_segment_length_s=imu_config.min_segment_length_s,
        )

        # Extract accelerometer data for filtering
        accel_data = df_acc_proc[imu_config.accelerometer_colnames].values

        # Define filter configurations for high-pass and low-pass
        filter_renaming_configs = {
            "hp": {
                "result_columns": imu_config.accelerometer_colnames,
                "replace_original": True,
            }
        }

        # Apply filters in a loop
        for passband, filter_config in filter_renaming_configs.items():
            filtered_data = butterworth_filter_per_segment(
                data=accel_data,
                segment_nrs=df_acc_proc.get(DataColumns.DATA_SEGMENT_NR),
                order=imu_config.filter_order,
                cutoff_frequency=imu_config.lower_cutoff_frequency,
                passband=passband,
                sampling_frequency=imu_config.sampling_frequency,
            )

            # Replace or add new columns based on configuration
            df_acc_proc[filter_config["result_columns"]] = filtered_data

    else:
        df_ppg_overlapping = df_ppg

    # Resample PPG data
    df_ppg_proc, ppg_config = resample_data(
        df=df_ppg_overlapping,
        values_column_names=list(ppg_config.d_channels_ppg.keys()),
        config=ppg_config,
        auto_segment=DataColumns.DATA_SEGMENT_NR in df_ppg_overlapping.columns,
    )

    # Extract accelerometer data for filtering
    ppg_data = df_ppg_proc[ppg_config.ppg_colname].values

    # Define filter configurations for high-pass and low-pass
    filter_renaming_configs = {
        "bandpass": {"result_columns": ppg_config.ppg_colname, "replace_original": True}
    }

    # Apply filters in a loop
    for passband, filter_config in filter_renaming_configs.items():
        filtered_data = butterworth_filter_per_segment(
            data=ppg_data,
            segment_nrs=df_ppg_proc.get(DataColumns.DATA_SEGMENT_NR),
            order=ppg_config.filter_order,
            cutoff_frequency=[
                ppg_config.lower_cutoff_frequency,
                ppg_config.upper_cutoff_frequency,
            ],
            passband=passband,
            sampling_frequency=ppg_config.sampling_frequency,
        )

        # Replace or add new columns based on configuration
        df_ppg_proc[filter_config["result_columns"]] = filtered_data

    if df_acc is not None and imu_config is not None:
        return df_ppg_proc, df_acc_proc
    else:
        return df_ppg_proc, None


def extract_overlapping_segments(
    df_ppg: pd.DataFrame,
    df_acc: pd.DataFrame,
    time_colname_ppg: str,
    time_colname_imu: str,
    start_time_ppg: str,
    start_time_acc: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract DataFrames with overlapping data segments between accelerometer
    (from the IMU) and PPG datasets based on their timestamps.

    Parameters
    ----------
    df_ppg : pd.DataFrame
        DataFrame containing PPG data.
    df_acc : pd.DataFrame
        DataFrame containing accelerometer data from the IMU.
    time_colname_ppg : str
        The name of the column containing the time data in the PPG dataframe.
    time_colname_imu : str
        The name of the column containing the time data in the IMU dataframe.
    start_time_ppg : str
        iso8601 formatted start time of the PPG data.
    start_time_acc : str
        iso8601 formatted start time of the accelerometer data.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        DataFrames containing the overlapping segments (time and values) of
        PPG and accelerometer data.
    """
    # Convert start times to Unix timestamps
    datetime_ppg_start = datetime.fromisoformat(start_time_ppg.replace("Z", "+00:00"))
    start_unix_ppg = int(datetime_ppg_start.timestamp())
    datetime_acc_start = datetime.fromisoformat(start_time_acc.replace("Z", "+00:00"))
    start_acc_ppg = int(datetime_acc_start.timestamp())

    # Calculate the time in Unix timestamps for each dataset because the
    # timestamps are relative to the start time
    ppg_time = df_ppg[time_colname_ppg] + start_unix_ppg
    acc_time = df_acc[time_colname_imu] + start_acc_ppg

    # Determine the overlapping time interval
    start_time = max(ppg_time.iloc[0], acc_time.iloc[0])
    end_time = min(ppg_time.iloc[-1], acc_time.iloc[-1])

    # Extract indices for overlapping segments
    ppg_start_index = np.searchsorted(ppg_time, start_time, "left")
    ppg_end_index = np.searchsorted(ppg_time, end_time, "right") - 1
    acc_start_index = np.searchsorted(acc_time, start_time, "left")
    acc_end_index = np.searchsorted(acc_time, end_time, "right") - 1

    # Extract overlapping segments from DataFrames
    df_ppg_overlapping = df_ppg.iloc[ppg_start_index : ppg_end_index + 1]
    df_acc_overlapping = df_acc.iloc[acc_start_index : acc_end_index + 1]

    return df_ppg_overlapping, df_acc_overlapping
