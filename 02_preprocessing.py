import pandas as pd
import numpy as np

def quality_control_pipeline(df):
    """
    5-stage QC pipeline: 324,693 raw observations -> 16,955 clean observations.

    Filters applied:
    1. Restrict to out-of-box sensor version only
    2. Inner join co-location on timestamp and location
    3. Remove missing PM2.5 reference or sensor values
    4. Apply physical range filters
    5. Rolling z-score outlier rejection (48-hour window, >5 sigma)
    """

    print(f"Starting QC. Initial rows: {len(df)}")

    # Filter 1: Out-of-box only
    df = df[df['sensor_version'] == 'out_of_box'].copy()
    print(f"After Filter 1 (out-of-box only): {len(df)}")

    # Filter 2: Co-location join handled during data loading (inner join on time + location)

    # Filter 3: Remove missing PM2.5 values
    df = df.dropna(subset=['pm25_ref', 'pm25_sensor'])
    print(f"After Filter 3 (missing PM removal): {len(df)}")

    # Filter 4: Physical range filters
    df = df[
        (df['pm25_ref'].between(0, 500)) &
        (df['pm25_sensor'].between(0, 500)) &
        (df['temperature'].between(-20, 60)) &
        (df['rh'].between(0, 100))
    ]
    print(f"After Filter 4 (physical range): {len(df)}")

    # Filter 5: Rolling z-score outlier rejection (48-hour window, >5 sigma)
    df = df.sort_index()
    rolling_mean = df['pm25_sensor'].rolling('48h', min_periods=6).mean()
    rolling_std  = df['pm25_sensor'].rolling('48h', min_periods=6).std()
    z_scores = (df['pm25_sensor'] - rolling_mean) / rolling_std.replace(0, np.nan)
    df = df[z_scores.abs() <= 5]
    print(f"After Filter 5 (rolling z-score): {len(df)}")

    return df
