"""Build engineered features for the credit-score project."""

import logging
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.utils import get_feature_columns, load_config, load_dataset, save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def build_preprocessor(config: dict) -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric and categorical features."""
    features_cfg = config.get("features", {})
    numeric_features = [col for col in features_cfg.get("numeric_features", []) if col != features_cfg.get("target_column")]
    categorical_features = [col for col in features_cfg.get("categorical_features", []) if col != features_cfg.get("target_column")]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def main() -> None:
    config = load_config()
    df = load_dataset(config, use_cleaned=True)

    selected_features, target_column = get_feature_columns(config)
    available_features = [col for col in selected_features if col in df.columns]

    if not available_features:
        raise ValueError("No valid feature columns were found in the configured feature list.")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in the dataset.")

    X = df[available_features].copy()
    y = df[target_column].copy()

    preprocessor = build_preprocessor(config)
    X_processed = preprocessor.fit_transform(X, y)

    feature_names = preprocessor.get_feature_names_out()
    processed_df = pd.DataFrame(X_processed, columns=feature_names)
    processed_df[target_column] = y.reset_index(drop=True).values

    output_path = config.get("paths", {}).get("processed_features_file", "data/processed_features.csv")
    saved_path = save_dataset(processed_df, output_path, index=False)

    logger.info("Feature engineering completed successfully.")
    logger.info(f"Saved processed features to {saved_path}")
    logger.info(f"Processed shape: {processed_df.shape}")


if __name__ == "__main__":
    main()
