"""Feature engineering pipeline for the bike rental prediction task.

This module is intentionally independent from any model choice. It consumes the
raw train/test DataFrame, reuses data_loader.parse_datetime(), and returns a
numeric feature matrix with a stable column order for both train and test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from data_loader import PROJECT_ROOT, load_test, load_train, parse_datetime
except ImportError:  # Allows `python -m src.feature_engineering` from project root.
    from src.data_loader import PROJECT_ROOT, load_test, load_train, parse_datetime


CATEGORICAL_CATEGORIES: dict[str, list[int]] = {
    "season": [1, 2, 3, 4],
    "month": list(range(1, 13)),
    "hour": list(range(24)),
    "weekday": list(range(7)),
    "weathersit": [1, 2, 3, 4],
}

BASE_NUMERIC_FEATURES = [
    "yr",
    "holiday",
    "workingday",
    "temp",
    "hum",
    "windspeed",
    "is_weekend",
    "day",
]

DERIVED_FEATURES = [
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "weekday_sin",
    "weekday_cos",
    "temp_squared",
    "hum_squared",
    "windspeed_squared",
    "temp_hum",
    "temp_windspeed",
    "hum_windspeed",
    "workingday_hour",
    "holiday_hour",
    "rush_hour",
    "morning_rush",
    "evening_rush",
    "rush_workingday",
    "night_hour",
    "bad_weather",
    "weather_hour",
    "bad_weather_rush",
]


def get_feature_columns() -> list[str]:
    """Return the expected output columns in deterministic order."""
    dummy_columns = [
        f"{column}_{category}"
        for column, categories in CATEGORICAL_CATEGORIES.items()
        for category in categories
    ]
    return BASE_NUMERIC_FEATURES + DERIVED_FEATURES + dummy_columns


def _ensure_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add parsed time columns when the caller passes raw data."""
    required = {"hour", "month", "day", "is_weekend"}
    if required.issubset(df.columns):
        return df.copy()
    return parse_datetime(df)


def _validate_required_columns(df: pd.DataFrame) -> None:
    required = {
        "season",
        "yr",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "hum",
        "windspeed",
        "hour",
        "month",
        "day",
        "is_weekend",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")


def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time, weather, non-linear, and interaction features."""
    out = df.copy()

    hour_angle = 2 * np.pi * out["hour"] / 24
    month_angle = 2 * np.pi * (out["month"] - 1) / 12
    weekday_angle = 2 * np.pi * out["weekday"] / 7

    out["hour_sin"] = np.sin(hour_angle)
    out["hour_cos"] = np.cos(hour_angle)
    out["month_sin"] = np.sin(month_angle)
    out["month_cos"] = np.cos(month_angle)
    out["weekday_sin"] = np.sin(weekday_angle)
    out["weekday_cos"] = np.cos(weekday_angle)

    out["temp_squared"] = out["temp"] ** 2
    out["hum_squared"] = out["hum"] ** 2
    out["windspeed_squared"] = out["windspeed"] ** 2
    out["temp_hum"] = out["temp"] * out["hum"]
    out["temp_windspeed"] = out["temp"] * out["windspeed"]
    out["hum_windspeed"] = out["hum"] * out["windspeed"]

    out["workingday_hour"] = out["workingday"] * out["hour"]
    out["holiday_hour"] = out["holiday"] * out["hour"]

    out["morning_rush"] = out["hour"].isin([7, 8, 9]).astype(int)
    out["evening_rush"] = out["hour"].isin([17, 18, 19]).astype(int)
    out["rush_hour"] = (out["morning_rush"] | out["evening_rush"]).astype(int)
    out["rush_workingday"] = out["rush_hour"] * out["workingday"]
    out["night_hour"] = out["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)

    out["bad_weather"] = out["weathersit"].isin([3, 4]).astype(int)
    out["weather_hour"] = out["weathersit"] * out["hour"]
    out["bad_weather_rush"] = out["bad_weather"] * out["rush_hour"]

    return out


def _one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals with fixed categories for train/test parity."""
    categorical = pd.DataFrame(index=df.index)
    for column, categories in CATEGORICAL_CATEGORIES.items():
        categorical[column] = pd.Categorical(df[column].astype(int), categories=categories)
    return pd.get_dummies(categorical, prefix=categorical.columns, dtype=np.int8)


def process_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw or datetime-parsed data into model-ready numeric features."""
    parsed = _ensure_datetime_features(df)
    _validate_required_columns(parsed)

    enriched = _add_derived_features(parsed)

    numeric = enriched[BASE_NUMERIC_FEATURES + DERIVED_FEATURES].copy()
    dummies = _one_hot_encode(enriched)

    features = pd.concat([numeric, dummies], axis=1)
    features = features.reindex(columns=get_feature_columns(), fill_value=0)
    return features.astype(np.float32)


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """Team-standard wrapper. Equivalent to process_features(df)."""
    return process_features(df)


def build_feature_matrices(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load/process train and test data, returning X_train, y_train, X_test."""
    train = load_train() if train_df is None else train_df.copy()
    test = load_test() if test_df is None else test_df.copy()

    if "cnt" not in train.columns:
        raise ValueError("Training data must contain target column 'cnt'.")

    x_train = process_features(train)
    y_train = train["cnt"].copy()
    x_test = process_features(test)

    if list(x_train.columns) != list(x_test.columns):
        raise AssertionError("Train/test feature columns are not aligned.")

    return x_train, y_train, x_test


def save_feature_matrices(output_dir: str | Path = "feature") -> tuple[Path, Path]:
    """Save processed features for teammates who prefer CSV handoff."""
    train = load_train()
    test = load_test()
    x_train, y_train, x_test = build_feature_matrices(train, test)

    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.mkdir(parents=True, exist_ok=True)

    train_path = output_path / "train_features.csv"
    test_path = output_path / "test_features.csv"

    pd.concat([x_train, y_train.rename("cnt")], axis=1).to_csv(train_path, index=False)
    pd.concat([test[["ID"]].reset_index(drop=True), x_test.reset_index(drop=True)], axis=1).to_csv(
        test_path,
        index=False,
    )
    return train_path, test_path


def _run_self_check(save: bool = False, output_dir: str = "feature") -> None:
    x_train, y_train, x_test = build_feature_matrices()

    print("Feature engineering self-check passed.")
    print(f"X_train shape: {x_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape:  {x_test.shape}")
    print(f"Feature count: {len(get_feature_columns())}")
    print(f"First 10 features: {get_feature_columns()[:10]}")

    if save:
        train_path, test_path = save_feature_matrices(output_dir)
        print(f"Saved train features to: {train_path}")
        print(f"Saved test features to:  {test_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate bike rental features.")
    parser.add_argument("--save", action="store_true", help="Save feature CSV files.")
    parser.add_argument("--output-dir", default="feature", help="Directory for saved feature CSV files.")
    args = parser.parse_args()
    _run_self_check(save=args.save, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
