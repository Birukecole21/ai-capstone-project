"""Shared utility functions for the credit-score project."""

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def to_float(x):
    """Convert comma-separated numeric strings with optional currency symbols to float."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, str):
        text = x.strip().replace("$", "").replace(",", "")
        try:
            return float(text)
        except ValueError:
            return x
    return x


def clean_los(x):
    """Convert values like '120+' to an integer."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, str):
        text = x.strip().replace("+", "")
        try:
            return int(text)
        except ValueError:
            return x
    return x


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict:
    """Load the YAML configuration file for this project."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path

    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(path_value: Union[str, Path]) -> Path:
    """Resolve a project-relative path to an absolute path."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_dataset(config: Optional[dict] = None, use_cleaned: bool = True) -> pd.DataFrame:
    """Load the raw or cleaned dataset based on the project config."""
    if config is None:
        config = load_config()

    paths = config.get("paths", {})
    output_file = paths.get("output_file", "processed/credit_score_cleaned.csv")
    input_file = paths.get("input_file", "raw/credit_score.csv")

    if use_cleaned:
        cleaned_path = resolve_path(output_file)
        if cleaned_path.exists():
            return pd.read_csv(cleaned_path)

    raw_path = resolve_path(input_file)
    return pd.read_csv(raw_path)


def save_dataset(df: pd.DataFrame, output_path: Union[str, Path], index: bool = False) -> Path:
    """Save a dataframe to disk and return the full file path."""
    target_path = resolve_path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_path, index=index)
    return target_path


def get_feature_columns(config: Optional[dict] = None) -> tuple[list[str], str]:
    """Return feature columns and the target column from config."""
    if config is None:
        config = load_config()

    features = config.get("features", {})
    target_column = features.get("target_column", "DEFAULT")
    categorical_features = features.get("categorical_features", [])
    numeric_features = features.get("numeric_features", [])
    drop_columns = features.get("drop_columns", [])

    selected_features = [
        col for col in categorical_features + numeric_features
        if col not in drop_columns and col != target_column
    ]
    return selected_features, target_column


def prepare_features(df: pd.DataFrame, config: Optional[dict] = None) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare a feature matrix and target vector for modeling."""
    if config is None:
        config = load_config()

    features, target_column = get_feature_columns(config)
    data = df.copy()

    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset")

    available_features = [col for col in features if col in data.columns]
    X = data[available_features].copy()
    y = data[target_column].copy()

    for col in X.select_dtypes(include=[np.number]).columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].fillna(X[col].median())

    for col in X.select_dtypes(exclude=[np.number]).columns:
        X[col] = X[col].astype(str).replace({"nan": "unknown", "None": "unknown", "np.nan": "unknown"})
        X[col] = X[col].fillna("unknown")

    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    y = pd.to_numeric(y, errors="coerce")
    y = y.fillna(0)
    return X, y
