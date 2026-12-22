import datetime
import json
import logging
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from paradigma.classification import ClassifierPackage
from paradigma.config import IMUConfig, TremorConfig
from paradigma.constants import DataColumns
from paradigma.feature_extraction import (
    compute_mfccs,
    compute_power_in_bandwidth,
    compute_total_power,
    extract_frequency_peak,
    extract_tremor_power,
)
from paradigma.preprocessing import preprocess_imu_data
from paradigma.segmenting import (
    WindowedDataExtractor,
    tabulate_windows_within_data_segments,
)
from paradigma.util import aggregate_parameter, round_detected_frequency


def extract_tremor_features(df: pd.DataFrame, config: TremorConfig) -> pd.DataFrame:
    """
    This function groups sequences of timestamps into windows and subsequently extracts
    tremor features from windowed gyroscope data.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing sensor data, which includes time and
        gyroscope data. The data should be structured with the necessary
        columns as specified in the `config`.

    config : TremorConfig
        Configuration object containing parameters for feature extraction,
        including column names for time, gyroscope data, as well as settings
        for windowing, and feature computation.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing extracted tremor features and a column
        corresponding to time.

    Notes
    -----
    - This function groups the data into windows based on timestamps. If
      `data_segment_nr` exists, no window crosses a recording gap.
    - The input DataFrame must include columns as specified in the
      `config` object for proper feature extraction.

    Raises
    ------
    ValueError
        If the input DataFrame does not contain the required columns as
        specified in the configuration or if any step in the feature
        extraction fails.
    """
    # Auto-detect sampling frequency if not set (e.g., when loading preprocessed data
    # directly)
    if config.sampling_frequency is None:
        time_diff = df[config.time_colname].diff().dropna()
        current_dt = time_diff.median()
        detected_fs = round_detected_frequency(1.0 / current_dt)
        config._set_sampling_frequency_detected(detected_fs)

    # group sequences of timestamps into windows
    windowed_colnames = [config.time_colname] + config.gyroscope_colnames
    windowed_data = tabulate_windows_within_data_segments(
        df,
        windowed_colnames,
        config.window_length_s,
        config.window_step_length_s,
        config.sampling_frequency,
    )

    extractor = WindowedDataExtractor(windowed_colnames)

    # Extract the start time and gyroscope data from the windowed data
    idx_time = extractor.get_index(config.time_colname)
    idx_gyro = extractor.get_slice(config.gyroscope_colnames)

    # Extract data
    start_time = np.min(windowed_data[:, :, idx_time], axis=1)
    windowed_gyro = windowed_data[:, :, idx_gyro]

    df_features = pd.DataFrame(start_time, columns=[config.time_colname])

    # Transform the signals from the temporal domain to the spectral domain
    # and extract tremor features
    df_spectral_features = extract_spectral_domain_features(windowed_gyro, config)

    # Combine spectral features with the start time
    df_features = pd.concat([df_features, df_spectral_features], axis=1)

    return df_features


def detect_tremor(
    df: pd.DataFrame, config: TremorConfig, full_path_to_classifier_package: str | Path
) -> pd.DataFrame:
    """
    Detects tremor in the input DataFrame using a pre-trained classifier and
    applies a threshold to the predicted probabilities.

    This function performs the following steps:
    1. Loads the pre-trained classifier and scaling parameters from the
       provided directory.
    2. Scales the relevant features in the input DataFrame (`df`) using the
       loaded scaling parameters.
    3. Makes predictions using the classifier to estimate the probability of
       tremor.
    4. Applies a threshold to the predicted probabilities to classify whether
       tremor is detected or not.
    5. Checks for rest tremor by verifying the frequency of the peak and
       below tremor power.
    6. Adds the predicted probabilities and the classification result to the
       DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing extracted tremor features. The
        DataFrame must include the necessary columns as specified in the
        classifier's feature names.

    config : TremorConfig
        Configuration object containing settings for tremor detection,
        including the frequency range for rest tremor.

    full_path_to_classifier_package : str | Path
        The path to the directory containing the classifier file, threshold
        value, scaler parameters, and other necessary input files for tremor
        detection.

    Returns
    -------
    pd.DataFrame
        The input DataFrame (`df`) with two additional columns:
        - `PRED_TREMOR_PROBA`: Predicted probability of tremor based on the
          classifier.
        - `PRED_TREMOR_LOGREG`: Binary classification result (True for tremor,
          False for no tremor), based on the threshold applied to
          `PRED_TREMOR_PROBA`.
        - `PRED_TREMOR_CHECKED`: Binary classification result (True for
          tremor, False for no tremor), after performing extra checks for
          rest tremor on `PRED_TREMOR_LOGREG`.
        - `PRED_ARM_AT_REST`: Binary classification result (True for arm at
          rest or stable posture, False for significant arm movement), based
          on the power below tremor.

    Notes
    -----
    - The threshold used to classify tremor is loaded from a file and
      applied to the predicted probabilities.

    Raises
    ------
    FileNotFoundError
        If the classifier, scaler, or threshold files are not found at the
        specified paths.
    ValueError
        If the DataFrame does not contain the expected features for
        prediction or if the prediction fails.

    """

    # Load the classifier package
    clf_package = ClassifierPackage.load(full_path_to_classifier_package)

    # Set classifier
    clf = clf_package.classifier
    feature_names_scaling = clf_package.scaler.feature_names_in_
    feature_names_predictions = clf.feature_names_in_

    # Apply scaling to relevant columns
    scaled_features = clf_package.transform_features(df.loc[:, feature_names_scaling])

    # Replace scaled features in a copy of the relevant features for prediction
    x_features = df.loc[:, feature_names_predictions].copy()
    x_features.loc[:, feature_names_scaling] = scaled_features

    # Get the tremor probability
    df[DataColumns.PRED_TREMOR_PROBA] = clf_package.predict_proba(x_features)

    # Make prediction based on pre-defined threshold
    df[DataColumns.PRED_TREMOR_LOGREG] = (
        df[DataColumns.PRED_TREMOR_PROBA] >= clf_package.threshold
    ).astype(int)

    # Perform extra checks for rest tremor
    peak_check = (df[DataColumns.FREQ_PEAK] >= config.fmin_rest_tremor) & (
        df[DataColumns.FREQ_PEAK] <= config.fmax_rest_tremor
    )  # peak within 3-7 Hz
    df[DataColumns.PRED_ARM_AT_REST] = (
        df[DataColumns.BELOW_TREMOR_POWER] <= config.movement_threshold
    ).astype(
        int
    )  # arm at rest or in stable posture
    df[DataColumns.PRED_TREMOR_CHECKED] = (
        (df[DataColumns.PRED_TREMOR_LOGREG] == 1)
        & peak_check
        & df[DataColumns.PRED_ARM_AT_REST]
    ).astype(int)

    return df


def aggregate_tremor(df: pd.DataFrame, config: TremorConfig):
    """
    Quantifies the amount of tremor time and tremor power, aggregated over
    all windows in the input dataframe. Tremor time is calculated as the
    number of the detected tremor windows, as percentage of the number of
    windows without significant non-tremor movement (at rest). For tremor
    power the following aggregates are derived: the median, mode and
    percentile of tremor power specified in the configuration object.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing the tremor predictions and computed
        tremor power.

    config : TremorConfig
        Configuration object containing the percentile for aggregating tremor
        power.

    Returns
    -------
    dict
        A dictionary with the aggregated tremor time and tremor power
        measures, as well as the number of valid days, the total number of
        windows, and the number of windows at rest available in the input
        dataframe.

    Notes
    -----
    - Tremor power is converted to log scale, after adding a constant of
      1, so that zero tremor power corresponds to a value of 0 in log
      scale.
    - The modal tremor power is computed based on gaussian kernel density
      estimation.
    - The number of valid days is only computed if the input dataframe contains
      a datetime column {config.time_colname}_dt.

    """

    if f"{config.time_colname}_dt" in df.columns:
        # Determine number of valid days
        nr_valid_days = df[f"{config.time_colname}_dt"].dt.date.unique().size
    else:
        nr_valid_days = None

    nr_windows_total = df.shape[0]  # number of windows in the input dataframe

    # Remove windows with detected non-tremor arm movements to control for
    # the amount of arm activities performed
    df_filtered = df.loc[df.pred_arm_at_rest == 1]
    nr_windows_rest = df_filtered.shape[
        0
    ]  # number of windows without non-tremor arm movement

    if (
        nr_windows_rest == 0
    ):  # if no windows without non-tremor arm movement are detected
        raise Warning("No windows without non-tremor arm movement are detected.")

    # Calculate tremor time
    n_windows_tremor = np.sum(df_filtered[DataColumns.PRED_TREMOR_CHECKED])
    # As percentage of total measured time without non-tremor arm movement
    perc_windows_tremor = n_windows_tremor / nr_windows_rest * 100

    # Initialize dictionary to store aggregated tremor power measures
    aggregated_tremor_power = {}

    # If no tremor is detected, the tremor power measures are set to NaN
    if n_windows_tremor == 0:
        aggregated_tremor_power["median_tremor_power"] = np.nan
        aggregated_tremor_power["mode_binned_tremor_power"] = np.nan
        aggregated_tremor_power["90p_tremor_power"] = np.nan

    else:

        # calculate aggregated tremor power measures
        tremor_power = df_filtered.loc[
            df_filtered[DataColumns.PRED_TREMOR_CHECKED] == 1, DataColumns.TREMOR_POWER
        ]
        tremor_power = np.log10(tremor_power + 1)  # convert to log scale

        for aggregate in config.aggregates_tremor_power:
            aggregate_name = f"{aggregate}_tremor_power"
            aggregated_tremor_power[aggregate_name] = aggregate_parameter(
                tremor_power, aggregate, config.evaluation_points_tremor_power
            )

    # store aggregates in json format
    d_aggregates = {
        "metadata": {
            "nr_valid_days": nr_valid_days,
            "nr_windows_total": nr_windows_total,
            "nr_windows_rest": nr_windows_rest,
        },
        "aggregated_tremor_measures": {
            "perc_windows_tremor": perc_windows_tremor,
            "median_tremor_power": aggregated_tremor_power["median_tremor_power"],
            "modal_tremor_power": aggregated_tremor_power["mode_binned_tremor_power"],
            "90p_tremor_power": aggregated_tremor_power["90p_tremor_power"],
        },
    }

    return d_aggregates


def extract_spectral_domain_features(data: np.ndarray, config) -> pd.DataFrame:
    """
    Compute spectral domain features from the gyroscope data.

    This function computes Mel-frequency cepstral coefficients (MFCCs), the
    frequency of the peak, the tremor power, and the below tremor power
    based on the total power spectral density of the windowed gyroscope
    data.

    Parameters
    ----------
    data : numpy.ndarray
        A 2D numpy array where each row corresponds to a window of gyroscope data.
    config : object
        Configuration object containing settings such as sampling frequency,
        window type, and MFCC parameters.

    Returns
    -------
    pd.DataFrame
        The feature dataframe containing the extracted spectral features,
        including MFCCs, the frequency of the peak, the tremor power and
        below tremor power for each window.

    """

    # Initialize a dictionary to hold the results
    feature_dict = {}

    # Initialize parameters
    sampling_frequency = config.sampling_frequency
    segment_length_psd_s = config.segment_length_psd_s
    segment_length_spectrogram_s = config.segment_length_spectrogram_s
    overlap_fraction = config.overlap_fraction
    spectral_resolution_psd = config.spectral_resolution_psd
    spectral_resolution_spectrogram = config.spectral_resolution_spectrogram
    window_type = "hann"

    # Compute the power spectral density
    segment_length_n = int(sampling_frequency * segment_length_psd_s)
    overlap_n = int(segment_length_n * overlap_fraction)
    window = signal.get_window(window_type, segment_length_n, fftbins=False)
    nfft = int(sampling_frequency / spectral_resolution_psd)

    freqs, psd = signal.welch(
        x=data,
        fs=sampling_frequency,
        window=window,
        nperseg=segment_length_n,
        noverlap=overlap_n,
        nfft=nfft,
        detrend=False,
        scaling="density",
        axis=1,
    )

    # Compute the spectrogram
    segment_length_n = int(sampling_frequency * segment_length_spectrogram_s)
    overlap_n = int(segment_length_n * overlap_fraction)
    window = signal.get_window(window_type, segment_length_n)
    nfft = int(sampling_frequency / spectral_resolution_spectrogram)

    f, t, stft_result = signal.stft(
        x=data,
        fs=sampling_frequency,
        window=window,
        nperseg=segment_length_n,
        noverlap=overlap_n,
        nfft=nfft,
        boundary=None,
        axis=1,
    )

    # Compute total power in the PSD and the total spectrogram (summed over
    # the three axes)
    total_psd = compute_total_power(psd)
    total_spectrogram = np.sum(
        np.abs(stft_result) * 100, axis=2
    )  # scaling factor of 100 to match with previous Matlab code which was
    # developed on a 100 Hz sampling frequency and 2 second window length

    # Compute the MFCC's
    config.mfcc_low_frequency = config.fmin_mfcc
    config.mfcc_high_frequency = config.fmax_mfcc
    config.mfcc_n_dct_filters = config.n_dct_filters_mfcc
    config.mfcc_n_coefficients = config.n_coefficients_mfcc

    mfccs = compute_mfccs(
        total_power_array=total_spectrogram,
        config=config,
        total_power_type="spectrogram",
        rounding_method="round",
        multiplication_factor=1,
    )

    # Combine the MFCCs into the features DataFrame
    mfcc_colnames = [f"mfcc_{x}" for x in range(1, config.mfcc_n_coefficients + 1)]
    for i, colname in enumerate(mfcc_colnames):
        feature_dict[colname] = mfccs[:, i]

    # Compute the frequency of the peak, non-tremor power and tremor power
    feature_dict[DataColumns.FREQ_PEAK] = extract_frequency_peak(
        freqs, total_psd, config.fmin_peak_search, config.fmax_peak_search
    )
    feature_dict[DataColumns.BELOW_TREMOR_POWER] = compute_power_in_bandwidth(
        freqs,
        total_psd,
        config.fmin_below_rest_tremor,
        config.fmax_below_rest_tremor,
        include_max=False,
        spectral_resolution=config.spectral_resolution_psd,
        cumulative_sum_method="sum",
    )
    feature_dict[DataColumns.TREMOR_POWER] = extract_tremor_power(
        freqs, total_psd, config.fmin_rest_tremor, config.fmax_rest_tremor
    )

    return pd.DataFrame(feature_dict)


def run_tremor_pipeline(
    df_prepared: pd.DataFrame,
    output_dir: str | Path,
    store_intermediate: list[str] = [],
    tremor_config: TremorConfig | None = None,
    imu_config: IMUConfig | None = None,
    start_dt: datetime.datetime | None = None,
    logging_level: int = logging.INFO,
    custom_logger: logging.Logger | None = None,
    run_steps: list[str] | None = None,
    return_intermediate: list[str] | None = None,
) -> dict:
    """
    High-level tremor analysis pipeline for a single segment.

    This function implements the complete tremor analysis workflow from the
    tremor tutorial:
    1. Preprocess gyroscope data
    2. Extract tremor features
    3. Detect tremor
    4. Quantify tremor (select relevant columns)

    Parameters
    ----------
    df_prepared : pd.DataFrame
        Prepared sensor data with time and gyroscope columns
    output_dir : str or Path
        Output directory for intermediate results (required)
    store_intermediate : list of str, default []
        Which intermediate results to store
    tremor_config : TremorConfig, optional
        Tremor analysis configuration
    imu_config : IMUConfig, optional
        IMU preprocessing configuration
    start_dt : datetime.datetime, optional
        Start datetime for the data segment. Used to compute absolute
        datetime values. If None, timestamps will be relative.
    logging_level : int, default logging.INFO
        Logging level using standard logging constants
    custom_logger : logging.Logger, optional
        Custom logger instance
    run_steps : list[str], optional
        Which steps to execute: 'preprocessing', 'classification', 'quantification'.
        Must be a contiguous sequence starting from 'preprocessing'.
        If None, defaults to running all steps.
    return_intermediate : list[str], optional
        Which intermediate results to include in the return dict.
        Must be a subset of run_steps.
        If None, defaults to only returning quantification.

    Returns
    -------
    dict
        A dictionary containing pipeline results with the following possible keys:
        - 'preprocessing': DataFrame with preprocessed gyroscope data
        (if 'preprocessing' in return_intermediate)
        - 'classification': DataFrame with classification results
        (if 'classification' in return_intermediate)
        - 'quantification': DataFrame with tremor quantification
        (if 'quantification' in return_intermediate)
          Columns include: time, pred_arm_at_rest, pred_tremor_checked, tremor_power
        - '_steps_executed': List of steps that were actually executed
        - '_error': Error message if an error occurred (None if successful)

    """
    # Setup logger
    active_logger = (
        custom_logger if custom_logger is not None else logging.getLogger(__name__)
    )
    if custom_logger is None:
        active_logger.setLevel(logging_level)

    if tremor_config is None:
        tremor_config = TremorConfig()
    if imu_config is None:
        imu_config = IMUConfig()

    # Initialize run_steps and return_intermediate
    if run_steps is None:
        run_steps = ["preprocessing", "classification", "quantification"]
    if return_intermediate is None:
        return_intermediate = ["quantification"]

    # Validate run_steps and return_intermediate
    valid_steps = ["preprocessing", "classification", "quantification"]
    if not all(step in valid_steps for step in run_steps):
        invalid = [s for s in run_steps if s not in valid_steps]
        raise ValueError(f"Invalid steps in run_steps: {invalid}. Valid: {valid_steps}")

    if not all(step in run_steps for step in return_intermediate):
        invalid = [s for s in return_intermediate if s not in run_steps]
        raise ValueError(f"return_intermediate steps {invalid} are not in run_steps")

    steps_executed = []
    result_dict = {
        "preprocessing": None,
        "classification": None,
        "quantification": None,
        "_steps_executed": steps_executed,
        "_error": None,
    }

    output_dir = Path(output_dir)

    # Validate input data columns
    required_columns = [
        DataColumns.TIME,
        DataColumns.GYROSCOPE_X,
        DataColumns.GYROSCOPE_Y,
        DataColumns.GYROSCOPE_Z,
    ]
    missing_columns = [
        col for col in required_columns if col not in df_prepared.columns
    ]
    if missing_columns:
        active_logger.warning(
            f"Missing required columns for tremor pipeline: " f"{missing_columns}"
        )
        result_dict["_error"] = f"Missing columns: {missing_columns}"
        return result_dict

    # Step 1: Preprocess gyroscope data (following tutorial)
    if "preprocessing" in run_steps:
        try:
            active_logger.info("Step 1: Preprocessing gyroscope data")
            df_preprocessed = preprocess_imu_data(
                df_prepared,
                imu_config,
                sensor="gyroscope",
            )

            steps_executed.append("preprocessing")
            result_dict["preprocessing"] = df_preprocessed

            # Sync detected frequency to tremor config
            if imu_config.sampling_frequency is not None:
                tremor_config._set_sampling_frequency_detected(
                    imu_config.sampling_frequency
                )

            if "preprocessing" in store_intermediate:
                preprocessing_dir = output_dir / "preprocessing"
                preprocessing_dir.mkdir(parents=True, exist_ok=True)
                df_preprocessed.to_parquet(
                    preprocessing_dir / "tremor_preprocessed.parquet"
                )
                active_logger.info(f"Saved preprocessed data to {preprocessing_dir}")
        except Exception as e:
            active_logger.error(f"Error in preprocessing step: {e}")
            result_dict["_error"] = f"Preprocessing failed: {str(e)}"
            return result_dict
    else:
        # If preprocessing was skipped, still need base data for later steps
        df_preprocessed = df_prepared

    # Steps 2-3: Extract features and detect tremor (classification step)
    if "classification" in run_steps:
        try:
            active_logger.info("Step 2: Extracting tremor features")
            df_features = extract_tremor_features(df_preprocessed, tremor_config)

            # Step 3: Detect tremor
            active_logger.info("Step 3: Detecting tremor")
            try:
                classifier_path = (
                    files("paradigma.assets") / "tremor_detection_clf_package.pkl"
                )
                df_predictions = detect_tremor(
                    df_features, tremor_config, classifier_path
                )
            except Exception as e:
                active_logger.error(f"Tremor detection failed: {e}")
                result_dict["_error"] = f"Tremor detection failed: {str(e)}"
                return result_dict

            if "classification" in store_intermediate:
                classification_dir = output_dir / "classification"
                classification_dir.mkdir(parents=True, exist_ok=True)
                df_predictions.to_parquet(
                    classification_dir / "tremor_predictions.parquet"
                )
                active_logger.info(f"Saved tremor predictions to {classification_dir}")

            result_dict["classification"] = df_predictions
            steps_executed.append("classification")
        except Exception as e:
            active_logger.error(f"Error in classification step: {e}")
            result_dict["_error"] = f"Classification failed: {str(e)}"
            return result_dict

    # Step 4: Quantify tremor (following tutorial pattern)
    if "quantification" in run_steps:
        try:
            # Need classification results for quantification
            if "classification" not in run_steps:
                active_logger.error(
                    "Quantification requires classification step to be run"
                )
                result_dict["_error"] = (
                    "Quantification requires classification step to be run"
                )
                return result_dict

            active_logger.info("Step 4: Quantifying tremor")

            # Select quantification columns as in the tutorial
            quantification_columns = [
                tremor_config.time_colname,
                DataColumns.PRED_ARM_AT_REST,
                DataColumns.PRED_TREMOR_CHECKED,
                DataColumns.TREMOR_POWER,
            ]

            # Check if all required columns exist
            available_columns = [
                col for col in quantification_columns if col in df_predictions.columns
            ]
            if len(available_columns) != len(quantification_columns):
                missing = set(quantification_columns) - set(available_columns)
                active_logger.warning(f"Missing quantification columns: {missing}")
                # Use available columns
                quantification_columns = available_columns

            df_quantification = df_predictions[quantification_columns].copy()

            # Set tremor power to None for non-tremor windows (following tutorial)
            if (
                DataColumns.TREMOR_POWER in df_quantification.columns
                and DataColumns.PRED_TREMOR_CHECKED in df_quantification.columns
            ):
                df_quantification.loc[
                    df_quantification[DataColumns.PRED_TREMOR_CHECKED] == 0,
                    DataColumns.TREMOR_POWER,
                ] = None

            # Add datetime column if start_dt is available
            if start_dt is not None:
                if start_dt.tzinfo is None:
                    # Assume naive means UTC
                    start_dt = start_dt.replace(tzinfo=datetime.UTC)
                df_quantification[f"{tremor_config.time_colname}_dt"] = (
                    start_dt
                    + pd.to_timedelta(
                        df_quantification[tremor_config.time_colname], unit="s"
                    )
                )

            if "quantification" in store_intermediate:
                quantification_dir = output_dir / "quantification"
                quantification_dir.mkdir(parents=True, exist_ok=True)
                df_quantification.to_parquet(
                    quantification_dir / "tremor_quantification.parquet"
                )

                # Save quantification metadata
                quantification_meta = {
                    "total_windows": len(df_quantification),
                    "tremor_windows": (
                        int(df_quantification[DataColumns.PRED_TREMOR_CHECKED].sum())
                        if DataColumns.PRED_TREMOR_CHECKED in df_quantification.columns
                        else 0
                    ),
                    "columns": list(df_quantification.columns),
                }
                with open(
                    quantification_dir / "tremor_quantification_meta.json", "w"
                ) as f:
                    json.dump(quantification_meta, f, indent=2)

                active_logger.debug(
                    f"Saved tremor quantification to {quantification_dir}"
                )

            tremor_windows = (
                int(df_quantification[DataColumns.PRED_TREMOR_CHECKED].sum())
                if DataColumns.PRED_TREMOR_CHECKED in df_quantification.columns
                else 0
            )
            active_logger.info(
                f"Tremor analysis completed: {tremor_windows} tremor windows "
                f"detected from {len(df_quantification)} total windows"
            )

            result_dict["quantification"] = df_quantification
            steps_executed.append("quantification")
        except Exception as e:
            active_logger.error(f"Error in quantification step: {e}")
            result_dict["_error"] = f"Quantification failed: {str(e)}"
            return result_dict

    # Filter result dict to only include requested return steps
    filtered_result = {
        "_steps_executed": steps_executed,
        "_error": result_dict["_error"],
    }
    for step in return_intermediate:
        if step in ["preprocessing", "classification", "quantification"]:
            filtered_result[step] = result_dict.get(step)

    return filtered_result
