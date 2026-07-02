from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class DataVisualizer:
    """Create simple exploratory visualizations for tabular data."""

    def __init__(self, data: pd.DataFrame, output_dir: Optional[Path] = None) -> None:
        self.data = data.copy()
        self.output_dir = Path(output_dir) if output_dir else Path("report")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_target_distribution(self, target_column: str, figsize: tuple = (8, 5)) -> None:
        """Plot the distribution of the target variable."""
        if target_column not in self.data.columns:
            raise ValueError(f"Column '{target_column}' not found in dataset")

        plt.figure(figsize=figsize)
        sns.countplot(data=self.data, x=target_column)
        plt.title(f"Distribution of {target_column}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        output_path = self.output_dir / f"{target_column.lower()}_distribution.png"
        plt.savefig(output_path, dpi=300)
        plt.close()

    def plot_numeric_distributions(self, columns: Optional[list[str]] = None, figsize: tuple = (12, 8)) -> None:
        """Plot histograms for numeric columns."""
        if columns is None:
            columns = self.data.select_dtypes(include="number").columns.tolist()

        numeric_cols = [col for col in columns if col in self.data.columns and pd.api.types.is_numeric_dtype(self.data[col])]
        if not numeric_cols:
            raise ValueError("No numeric columns available for plotting")

        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_rows > 1 else [axes]

        for ax, col in zip(axes, numeric_cols):
            sns.histplot(self.data[col].dropna(), kde=True, ax=ax)
            ax.set_title(col)

        for ax in axes[len(numeric_cols):]:
            ax.axis("off")

        plt.tight_layout()
        output_path = self.output_dir / "numeric_distributions.png"
        plt.savefig(output_path, dpi=300)
        plt.close(fig)

    def plot_correlation_heatmap(self, columns: Optional[list[str]] = None, figsize: tuple = (12, 10)) -> None:
        """Plot a correlation heatmap for selected numeric columns."""
        if columns is None:
            columns = self.data.select_dtypes(include="number").columns.tolist()

        numeric_cols = [col for col in columns if col in self.data.columns and pd.api.types.is_numeric_dtype(self.data[col])]
        if len(numeric_cols) < 2:
            raise ValueError("At least two numeric columns are required for a correlation heatmap")

        corr = self.data[numeric_cols].corr()
        plt.figure(figsize=figsize)
        sns.heatmap(corr, annot=False, cmap="coolwarm", linewidths=0.5)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        output_path = self.output_dir / "correlation_heatmap.png"
        plt.savefig(output_path, dpi=300)
        plt.close()

    def plot_missing_values(self, figsize: tuple = (10, 6)) -> None:
        """Plot the percentage of missing values in each column."""
        missing_percent = (self.data.isna().mean() * 100).sort_values(ascending=False)
        missing_percent = missing_percent[missing_percent > 0]

        if missing_percent.empty:
            return

        plt.figure(figsize=figsize)
        sns.barplot(x=missing_percent.values, y=missing_percent.index)
        plt.title("Missing Values Percentage")
        plt.xlabel("Percentage")
        plt.ylabel("Column")
        plt.tight_layout()
        output_path = self.output_dir / "missing_values.png"
        plt.savefig(output_path, dpi=300)
        plt.close()


if __name__ == "__main__":
    sample_data = pd.DataFrame({
        "target": [0, 1, 1, 0, 1],
        "value1": [1, 2, 3, 4, 5],
        "value2": [5, 4, 3, 2, 1],
    })
    visualizer = DataVisualizer(sample_data, output_dir=Path("report"))
    visualizer.plot_target_distribution("target")
    visualizer.plot_numeric_distributions(["value1", "value2"])
    visualizer.plot_correlation_heatmap(["value1", "value2"])
