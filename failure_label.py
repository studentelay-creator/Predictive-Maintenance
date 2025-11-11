import pandas as pd
import numpy as np

def prepare_failure_dataset(df, failure_windows, sample_size=170000):
    # Step 1: Preprocess
    df = df.copy()

    df.rename(columns={'Unnamed: 0': 'Timesteps'}, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], dayfirst=True)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Step 2: Convert failure windows to datetime
    failure_windows = [(pd.to_datetime(start, dayfirst=True), pd.to_datetime(end, dayfirst=True)) for start, end in failure_windows]

    # Step 3: Extract context around failures
    context_frames = []
    for start, end in failure_windows:
        context_start = start - pd.Timedelta(hours=1)
        context_end = end + pd.Timedelta(minutes=10)
        context = df[(df["timestamp"] >= context_start) & (df["timestamp"] <= context_end)]
        context_frames.append(context)
    failure_context_df = pd.concat(context_frames).drop_duplicates().reset_index(drop=True)

    # Step 4: Label failures
    failure_context_df["failure"] = 0
    for start, end in failure_windows:
        mask = (failure_context_df["timestamp"] >= start) & (failure_context_df["timestamp"] <= end)
        failure_context_df.loc[mask, "failure"] = 1

    # Step 5: Label future failures
    failure_context_df["failure_in_60sec"] = (
        failure_context_df["failure"]
        .rolling(window=60, min_periods=1)
        .max()
        .shift(-59)
        .fillna(0)
        .astype(int)
    )

    # Step 6: Drop intermediate label
    failure_context_df.drop(columns=["failure"], inplace=True)

    # Step 7: Sample non-failure data
    exclusion_mask = pd.Series(False, index=df.index)
    for start, end in failure_windows:
        buffer_start = start - pd.Timedelta(hours=1)
        buffer_end = end + pd.Timedelta(hours=1)
        exclusion_mask |= (df["timestamp"] >= buffer_start) & (df["timestamp"] <= buffer_end)
    non_failure_df = df[~exclusion_mask].copy()
    non_failure_df["failure_in_60sec"] = 0
    # Ensure sample_size does not exceed available samples
    sample_size = min(sample_size, len(non_failure_df))
    non_failure_sample = non_failure_df.sample(n=sample_size, random_state=42)

    # Step 8: Combine and shuffle
    final_df = pd.concat([failure_context_df, non_failure_sample]).sample(frac=1, random_state=42).reset_index(drop=True)
    final_df["failure_in_60sec"] = final_df["failure_in_60sec"].astype(int)

    return final_df