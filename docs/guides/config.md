# Configuration Guide

Throughout the ParaDigMa toolbox, configuration objects are used to specify parameters for pipeline processes. All configuration classes are defined in `config.py` and can be imported using `from paradigma.config import X`.

Configuration classes use static column names defined in `constants.py` to ensure robustness and consistency across the codebase.

## Overview

Configuration classes are organized into two categories:

- **Sensor Configurations**: For sensors (IMU, PPG)
- **Domain Configurations**: For analysis pipelines (gait, tremor, pulse rate)

## Sensor Configurations

ParaDigMa supports processing two types of sensors: IMU (accelerometer + gyroscope)
and PPG.

### Instantiating a configuration object

To create a configuration object:

```python
from paradigma.config import IMUConfig, PPGConfig

imu_config = IMUConfig()
ppg_config = PPGConfig()
```

### Adaptive Frequency Handling

ParaDigMa detects the sampling frequency of each recording during preprocessing. It then
resamples the recording to a uniform time grid at that frequency. Window sizes and spectral
features follow it, so for IMU data you normally do not need to set anything.

```python
from paradigma.config import IMUConfig
from paradigma.preprocessing import preprocess_imu_data

imu_config = IMUConfig()
df_preprocessed = preprocess_imu_data(
    df_raw, imu_config, sensor="both", watch_side="left"
)

# After preprocessing, sampling_frequency holds the frequency of the processed data:
print(f"Sampling frequency: {imu_config.sampling_frequency} Hz")
```

Sensor clocks vary, so recordings from one sensor can be processed at slightly different
frequencies, for example 99 Hz and 101 Hz. To process all recordings at the same frequency,
set `resampling_frequency` before preprocessing:

```python
imu_config.resampling_frequency = 100
```

**Key Behaviors:**
- `sampling_frequency` is **read-only** and set during preprocessing.
- `resampling_frequency` defaults to `None`: each recording keeps its detected frequency.
- Do not set `resampling_frequency` above the frequency of your sensor. Upsampling may
  distort frequency-dependent features.
- If you do not set `resampling_frequency`, use a new configuration object for each
  recording. A reused object resamples later recordings to the frequency of the first one.
- During data preparation, ParaDigMa warns if the sampling frequency is not within 5 Hz of
  100 Hz. You can ignore this if your sensor records at another frequency.

## Domain Configurations

Domain configurations are defined for each analysis pipeline and correspond to processing steps:

1. **Preprocessing**: Raw signal preparation
2. **Feature Extraction**: Window-based feature computation
3. **Classification**: Segment detection (e.g., gait segments)
4. **Quantification**: Measure extraction from segments
5. **Aggregation**: Time-period aggregation (e.g., weekly)

### Using Domain Configs

Each domain (gait, tremor, pulse rate) has configuration classes for its specific processing steps. See the [API Reference](https://biomarkersparkinson.github.io/paradigma/autoapi/paradigma/index.html) for complete documentation of available configurations.

Example with gait analysis:

```python
from paradigma.config import IMUConfig, GaitConfig
from paradigma.orchestrator import run_paradigma

imu_config = IMUConfig()  # sampling_frequency will be auto-detected
gait_config = GaitConfig()

results = run_paradigma(
    dfs={'data': df},
    pipelines=['gait'],
    watch_side='left',
    imu_config=imu_config,
    gait_config=gait_config
)
```

## Best Practices

1. **Sampling Frequency**: ParaDigMa detects it for each recording. For IMU data you
normally do not need to set anything (see "Adaptive Frequency Handling" above).
2. **Column Names**: Verify that your DataFrame column names match the configuration, or
map your column names using the parameter `column_mapping`.
3. **Units**: Confirm that sensor data is in correct physical units (see [Sensor Requirements](https://biomarkersparkinson.github.io/paradigma/guides/sensor_requirements.html))
4. **Documentation**: Document any custom configurations (e.g., custom resampling rates)
in your analysis code

## See Also

- [Sensor Requirements](https://biomarkersparkinson.github.io/paradigma/guides/sensor_requirements.html) - Detailed sensor specifications
- [Coordinate System Guide](https://biomarkersparkinson.github.io/paradigma/guides/coordinate_system.html) - IMU axis alignment
- [API Reference](https://biomarkersparkinson.github.io/paradigma/autoapi/paradigma/config.html) - Complete configuration API
- [Data Preparation Tutorial](https://biomarkersparkinson.github.io/paradigma/tutorials/data_preparation.html) - Data preparation steps
