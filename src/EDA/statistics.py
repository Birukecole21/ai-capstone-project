"""Generate a statistical EDA report for the credit-score project."""

import logging
import sys
from pathlib import Path

import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.utils import get_feature_columns, load_config, load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def generate_statistical_report(config: dict) -> Path:
    """Generate and save a text report with key statistical insights."""
    paths = config.get("paths", {})
    report_dir = Path(paths.get("report_dir", "report")) / "statistics"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "statistical_summary.txt"

    df = load_dataset(config, use_cleaned=True)
    feature_columns, target_column = get_feature_columns(config)

    available_features = [col for col in feature_columns if col in df.columns]
    numeric_features = [
        col for col in available_features if pd.api.types.is_numeric_dtype(df[col])
    ]
    categorical_features = [
        col for col in available_features if col not in numeric_features
    ]

    logger.info("Generating statistical report...")

    with report_path.open("w", encoding="utf-8") as handle:
        handle.write("====================================================\n")
        handle.write("      STATISTICAL EXPLORATORY DATA ANALYSIS\n")
        handle.write("====================================================\n\n")

        handle.write("1. DATASET OVERVIEW\n")
        handle.write("----------------------------------------------------\n")
        handle.write(f"Rows: {df.shape[0]:,}\n")
        handle.write(f"Columns: {df.shape[1]:,}\n")
        handle.write(f"Target column: {target_column}\n")

        if target_column in df.columns:
            target_series = df[target_column].dropna()
            handle.write(f"Target dtype: {target_series.dtype}\n")
            if pd.api.types.is_numeric_dtype(target_series):
                handle.write(f"Target mean: {target_series.mean():.4f}\n")
                handle.write(f"Target median: {target_series.median():.4f}\n")
                handle.write(f"Target std: {target_series.std():.4f}\n")
                handle.write(f"Target skewness: {target_series.skew():.4f}\n")
                handle.write(f"Target kurtosis: {target_series.kurtosis():.4f}\n")
            else:
                counts = target_series.value_counts(dropna=False)
                handle.write("Target distribution:\n")
                for label, count in counts.items():
                    handle.write(f"  {label}: {count:,}\n")
        handle.write("\n")

        handle.write("2. NUMERIC FEATURE SUMMARY\n")
        handle.write("----------------------------------------------------\n")
        for column in numeric_features:
            if column in df.columns:
                series = df[column].dropna()
                if not series.empty:
                    handle.write(f"Feature: {column}\n")
                    handle.write(f"  Count: {series.count():,}\n")
                    handle.write(f"  Mean: {series.mean():.4f}\n")
                    handle.write(f"  Median: {series.median():.4f}\n")
                    handle.write(f"  Std: {series.std():.4f}\n")
                    handle.write(f"  Min: {series.min():.4f}\n")
                    handle.write(f"  Max: {series.max():.4f}\n")
                    handle.write(f"  Skewness: {series.skew():.4f}\n")
                    handle.write(f"  Kurtosis: {series.kurtosis():.4f}\n")
                    handle.write("\n")
        handle.write("\n")

        handle.write("3. CORRELATION WITH TARGET\n")
        handle.write("----------------------------------------------------\n")
        if target_column in df.columns and numeric_features:
            target_values = df[target_column].dropna()
            for column in numeric_features:
                valid_data = df[[column, target_column]].dropna()
                if len(valid_data) >= 2:
                    x_values = valid_data[column]
                    y_values = valid_data[target_column]
                    pearson_corr, pearson_p = stats.pearsonr(x_values, y_values)
                    spearman_corr, spearman_p = stats.spearmanr(x_values, y_values)
                    handle.write(f"Feature: {column}\n")
                    handle.write(f"  Pearson correlation: {pearson_corr:.4f} (p={pearson_p:.3e})\n")
                    handle.write(f"  Spearman correlation: {spearman_corr:.4f} (p={spearman_p:.3e})\n")
                    handle.write("\n")
        handle.write("\n")

        handle.write("4. CATEGORICAL FEATURE DISTRIBUTION\n")
        handle.write("----------------------------------------------------\n")
        for column in categorical_features:
            if column in df.columns:
                counts = df[column].fillna("unknown").value_counts(dropna=False)
                handle.write(f"Feature: {column} ({len(counts)} unique values)\n")
                for label, count in counts.head(5).items():
                    handle.write(f"  {label}: {count:,}\n")
                handle.write("\n")
        handle.write("\n")

        handle.write("5. MISSING VALUE ANALYSIS\n")
        handle.write("----------------------------------------------------\n")
        missing_counts = df.isna().sum()
        missing_pct = (missing_counts / len(df)) * 100
        missing_df = pd.DataFrame({"Missing Count": missing_counts, "Percentage (%)": missing_pct})
        missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values(
            by="Percentage (%)", ascending=False
        )

        if missing_df.empty:
            handle.write("No missing values detected.\n")
        else:
            for column, row in missing_df.iterrows():
                handle.write(
                    f"Feature: {column} -> {row['Missing Count']:,} ({row['Percentage (%)']:.2f}%)\n"
                )
        handle.write("\n")

        handle.write("6. MUTUAL INFORMATION\n")
        handle.write("----------------------------------------------------\n")
        if target_column in df.columns and numeric_features:
            mi_data = df[[*numeric_features, target_column]].dropna()
            if len(mi_data) > 1:
                x_data = mi_data[numeric_features]
                y_data = mi_data[target_column]
                if pd.api.types.is_numeric_dtype(y_data) and y_data.nunique() <= 10:
                    mi_scores = mutual_info_classif(x_data, y_data, random_state=42)
                else:
                    mi_scores = mutual_info_regression(x_data, y_data, random_state=42)
                mi_series = pd.Series(mi_scores, index=x_data.columns).sort_values(ascending=False)
                for column, score in mi_series.items():
                    handle.write(f"  {column}: {score:.4f}\n")
            else:
                handle.write("Not enough data to calculate mutual information.\n")
        else:
            handle.write("No numeric features available for mutual information analysis.\n")

        handle.write("\n====================================================\n")
        handle.write("End of Statistical Report\n")

    logger.info(f"Report successfully saved to {report_path}")
    return report_path


def main() -> None:
    config = load_config()
    generate_statistical_report(config)


if __name__ == "__main__":
    main()
