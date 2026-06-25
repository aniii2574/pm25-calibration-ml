def chronological_split(df):
    """
    Strict chronological split to prevent temporal data leakage.
    Train: 67% | Validation: 20% of train | Test: 33%
    """

    # Train/test split at 67%
    split_ts = df.index.min() + (df.index.max() - df.index.min()) * 0.67
    train_all = df[df.index < split_ts].copy()
    test      = df[df.index >= split_ts].copy()

    # Further split training into train (80%) and validation (20%)
    val_split = train_all.index.min() + (train_all.index.max() - train_all.index.min()) * 0.80
    train = train_all[train_all.index < val_split].copy()
    val   = train_all[train_all.index >= val_split].copy()

    print(f"Train:      {len(train):,} observations ({train.index.min().date()} to {train.index.max().date()})")
    print(f"Validation: {len(val):,} observations")
    print(f"Test:       {len(test):,} observations ({test.index.min().date()} to {test.index.max().date()})")

    return train, val, test
