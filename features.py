import pandas as pd

def engineer_features(df):
    df = df.copy()

    # Rolling statistics
    df["Oil_temp_roll"] = df["Oil_temperature"].rolling(window=3, min_periods=1).mean()
    df["DV_pressure_diff"] = df["DV_pressure"].diff()
    df["Motor_current_lag1"] = df["Motor_current"].shift(1)

    # Time-based features
    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    df["dayofweek"] = df["timestamp"].dt.dayofweek

    # Fill NaNs from lag/diff
    df.bfill(inplace=True)

    return df