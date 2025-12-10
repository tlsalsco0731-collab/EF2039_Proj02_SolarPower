# src/preprocess.py

import os
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def load_and_merge():
    """
    Load raw solar generation and weather data,
    merge them on datetime, and return a single DataFrame.
    You must adjust file names / column names to your dataset.
    """
    gen_path = RAW_DIR / "Plant_1_Generation_Data.csv"
    weather_path = RAW_DIR / "Plant_1_Weather_Sensor_Data.csv"

    gen = pd.read_csv(gen_path)
    weather = pd.read_csv(weather_path)

    # Adjust column names if needed
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"])
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"])

    # Merge on datetime (and plant/source id if needed)
    df = pd.merge_asof(
        gen.sort_values("DATE_TIME"),
        weather.sort_values("DATE_TIME"),
        on="DATE_TIME"
    )

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based features such as hour, dayofweek, etc.
    """
    df["hour"] = df["DATE_TIME"].dt.hour
    df["dayofweek"] = df["DATE_TIME"].dt.dayofweek
    df["dayofyear"] = df["DATE_TIME"].dt.dayofyear
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    return df


def filter_night_samples(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove samples with zero irradiation (typical night time)
    because solar power is always zero and not interesting
    for learning.
    """
    if "IRRADIATION" in df.columns:
        df = df[df["IRRADIATION"] > 0]
    return df


def train_val_test_split(df: pd.DataFrame, target_col: str = "AC_POWER"):
    """
    Split chronologically into train/val/test (70/15/15).
    Save to separate CSV files.
    """
    df = df.sort_values("DATE_TIME").reset_index(drop=True)

    feature_cols = [
        "hour", "dayofweek", "dayofyear", "is_weekend",
        "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE",
    ]

    # You can add more features if available
    X = df[feature_cols]
    y = df[target_col]

    full = df[feature_cols + [target_col]]

    n = len(full)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train = full.iloc[:train_end]
    val = full.iloc[train_end:val_end]
    test = full.iloc[val_end:]

    train.to_csv(PROC_DIR / "train.csv", index=False)
    val.to_csv(PROC_DIR / "val.csv", index=False)
    test.to_csv(PROC_DIR / "test.csv", index=False)

    print(f"Saved: {len(train)} train, {len(val)} val, {len(test)} test samples.")


def main():
    df = load_and_merge()
    df = add_time_features(df)
    df = filter_night_samples(df)

    # Drop rows with missing values
    df = df.dropna(subset=["AC_POWER", "IRRADIATION"])

    train_val_test_split(df, target_col="AC_POWER")


if __name__ == "__main__":
    main()
