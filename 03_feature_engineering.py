import numpy as np

def engineer_features(df):
    """
    Constructs 21 features across 4 categories.
    """

    # --- Base Features (8) ---
    # pm25_sensor, temperature, rh, dew_point,
    # pm10_sensor, pressure_sen, NO2_sen, O3_sen
    # (already present in dataframe)

    # --- Interaction & Nonlinear Features (5) ---
    df['rh_sq']        = df['rh'] ** 2                                      # Quadratic RH
    df['rh_pm_inter']  = df['rh'] * df['pm25_sensor']                       # RH x PM2.5
    df['t_rh_inter']   = df['temperature'] * df['rh']                       # T x RH
    df['pm_ratio']     = df['pm25_sensor'] / df['pm10_sensor'].clip(lower=0.1)  # PM2.5/PM10 ratio
    # pm25_roll_std added in rolling stats below

    # --- Temporal Cyclic Features (6) ---
    df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['dow_sin']  = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['dow_cos']  = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df['doy_sin']  = np.sin(2 * np.pi * df.index.dayofyear / 365)
    df['doy_cos']  = np.cos(2 * np.pi * df.index.dayofyear / 365)

    # --- Rolling Statistics (3) ---
    df['pm25_roll24'] = df.groupby('location')['pm25_sensor'].transform(
        lambda x: x.rolling('24h', min_periods=6).mean()
    )
    df['pm25_roll72'] = df.groupby('location')['pm25_sensor'].transform(
        lambda x: x.rolling('72h', min_periods=12).mean()
    )
    df['pm25_roll_std'] = df.groupby('location')['pm25_sensor'].transform(
        lambda x: x.rolling('24h', min_periods=6).std()
    )

    # Drop rows with NaN from rolling features (72h warm-up period)
    df = df.dropna(subset=['pm25_roll72'])
    print(f"After feature engineering and warm-up drop: {len(df)} rows, {df.shape[1]} columns")

    return df


FEATURE_COLS = [
    'pm25_sensor', 'temperature', 'rh', 'dew_point',
    'pm10_sensor', 'pressure_sen', 'NO2_sen', 'O3_sen',
    'rh_sq', 'rh_pm_inter', 't_rh_inter', 'pm_ratio',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'doy_sin', 'doy_cos',
    'pm25_roll24', 'pm25_roll72', 'pm25_roll_std'
]

TARGET_COL = 'pm25_ref'
