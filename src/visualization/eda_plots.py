"""
EDA Visualization Module
========================

Exploratory Data Analysis visualizations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class EDAVisualizer:
    """
    Exploratory Data Analysis visualizations for customer churn.
    """

    def __init__(
        self,
        figsize: Tuple[int, int] = (12, 8),
        style: str = "whitegrid",
        palette: str = "viridis",
    ):
        """
        Initialize EDAVisualizer.

        Args:
            figsize: Default figure size.
            style: Seaborn style.
            palette: Color palette.
        """
        self.figsize = figsize
        self.style = style
        self.palette = palette
        sns.set_style(style)
        sns.set_palette(palette)

    def plot_target_distribution(
        self,
        df: pd.DataFrame,
        target_col: str = "Churn",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot target variable distribution.

        Args:
            df: DataFrame with target.
            target_col: Target column name.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Value counts
        churn_counts = df[target_col].value_counts()
        axes[0].bar(["No Churn", "Churn"], churn_counts.values, color=["#3498db", "#e74c3c"])
        axes[0].set_xlabel("Churn Status", fontsize=12)
        axes[0].set_ylabel("Count", fontsize=12)
        axes[0].set_title("Churn Distribution (Counts)", fontsize=14)

        # Add value labels
        for i, v in enumerate(churn_counts.values):
            axes[0].text(i, v + 100, str(v), ha="center", fontsize=11, fontweight="bold")

        # Percentage
        churn_pct = churn_counts / len(df) * 100
        colors = ["#3498db", "#e74c3c"]
        wedges, texts, autotexts = axes[1].pie(
            churn_pct,
            labels=["No Churn", "Churn"],
            autopct="%1.1f%%",
            colors=colors,
            explode=(0, 0.05),
            shadow=True,
        )
        axes[1].set_title("Churn Distribution (%)", fontsize=14)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved target distribution plot to {save_path}")

        return fig

    def plot_numerical_distributions(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str],
        target_col: str = "Churn",
        ncols: int = 3,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot distributions of numerical features.

        Args:
            df: DataFrame with features.
            numerical_cols: List of numerical column names.
            target_col: Target column name.
            ncols: Number of columns in subplot grid.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        nrows = (len(numerical_cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = axes.flatten()

        for i, col in enumerate(numerical_cols):
            sns.histplot(
                data=df,
                x=col,
                hue=target_col,
                kde=True,
                ax=axes[i],
                alpha=0.6,
            )
            axes[i].set_title(f"Distribution of {col}", fontsize=11)
            axes[i].set_xlabel("")

        # Hide unused subplots
        for j in range(len(numerical_cols), len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Numerical Feature Distributions by Churn", fontsize=14, y=1.02)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved numerical distributions to {save_path}")

        return fig

    def plot_categorical_distributions(
        self,
        df: pd.DataFrame,
        categorical_cols: List[str],
        target_col: str = "Churn",
        ncols: int = 3,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot distributions of categorical features.

        Args:
            df: DataFrame with features.
            categorical_cols: List of categorical column names.
            target_col: Target column name.
            ncols: Number of columns in subplot grid.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        nrows = (len(categorical_cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = axes.flatten()

        for i, col in enumerate(categorical_cols):
            churn_rate = df.groupby(col)[target_col].mean().sort_values(ascending=False)
            sns.barplot(
                x=churn_rate.index,
                y=churn_rate.values,
                ax=axes[i],
                palette="RdYlGn_r",
            )
            axes[i].set_title(f"Churn Rate by {col}", fontsize=11)
            axes[i].set_xlabel("")
            axes[i].set_ylabel("Churn Rate")
            axes[i].tick_params(axis="x", rotation=45)
            axes[i].axhline(y=df[target_col].mean(), color="red", linestyle="--", alpha=0.7)

        # Hide unused subplots
        for j in range(len(categorical_cols), len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Churn Rate by Categorical Features", fontsize=14, y=1.02)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved categorical distributions to {save_path}")

        return fig

    def plot_correlation_matrix(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot correlation matrix.

        Args:
            df: DataFrame with features.
            numerical_cols: List of numerical column names.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        corr = df[numerical_cols].corr()

        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            square=True,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_title("Correlation Matrix", fontsize=14)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved correlation matrix to {save_path}")

        return fig

    def plot_churn_by_tenure(
        self,
        df: pd.DataFrame,
        tenure_col: str = "tenure",
        target_col: str = "Churn",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot churn rate by tenure.

        Args:
            df: DataFrame with features.
            tenure_col: Tenure column name.
            target_col: Target column name.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        # Create tenure groups
        df_plot = df.copy()
        df_plot["tenure_group"] = pd.cut(
            df_plot[tenure_col],
            bins=[0, 12, 24, 36, 48, 60, float("inf")],
            labels=["0-12", "13-24", "25-36", "37-48", "49-60", "60+"],
        )

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Churn rate by tenure group
        churn_by_tenure = df_plot.groupby("tenure_group", observed=True)[target_col].mean()
        axes[0].bar(
            churn_by_tenure.index,
            churn_by_tenure.values,
            color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(churn_by_tenure))),
        )
        axes[0].set_xlabel("Tenure (months)", fontsize=12)
        axes[0].set_ylabel("Churn Rate", fontsize=12)
        axes[0].set_title("Churn Rate by Tenure Group", fontsize=14)
        axes[0].axhline(y=df_plot[target_col].mean(), color="red", linestyle="--", alpha=0.7)

        # Distribution of tenure by churn
        for churn_val, color in zip([0, 1], ["#3498db", "#e74c3c"]):
            subset = df_plot[df_plot[target_col] == churn_val]
            axes[1].hist(
                subset[tenure_col],
                bins=30,
                alpha=0.6,
                label=f"Churn = {churn_val}",
                color=color,
            )
        axes[1].set_xlabel("Tenure (months)", fontsize=12)
        axes[1].set_ylabel("Count", fontsize=12)
        axes[1].set_title("Tenure Distribution by Churn", fontsize=14)
        axes[1].legend()

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved churn by tenure plot to {save_path}")

        return fig

    def plot_churn_by_charges(
        self,
        df: pd.DataFrame,
        charges_col: str = "MonthlyCharges",
        target_col: str = "Churn",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot churn by charges.

        Args:
            df: DataFrame with features.
            charges_col: Charges column name.
            target_col: Target column name.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Box plot
        sns.boxplot(
            x=target_col,
            y=charges_col,
            data=df,
            ax=axes[0],
            palette=["#3498db", "#e74c3c"],
        )
        axes[0].set_xlabel("Churn", fontsize=12)
        axes[0].set_ylabel(charges_col, fontsize=12)
        axes[0].set_title(f"{charges_col} Distribution by Churn", fontsize=14)
        axes[0].set_xticklabels(["No Churn", "Churn"])

        # Violin plot
        sns.violinplot(
            x=target_col,
            y=charges_col,
            data=df,
            ax=axes[1],
            palette=["#3498db", "#e74c3c"],
        )
        axes[1].set_xlabel("Churn", fontsize=12)
        axes[1].set_ylabel(charges_col, fontsize=12)
        axes[1].set_title(f"{charges_col} Violin Plot by Churn", fontsize=14)
        axes[1].set_xticklabels(["No Churn", "Churn"])

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved churn by charges plot to {save_path}")

        return fig

    def plot_service_usage(
        self,
        df: pd.DataFrame,
        service_cols: List[str],
        target_col: str = "Churn",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot churn rate by service usage.

        Args:
            df: DataFrame with features.
            service_cols: List of service column names.
            target_col: Target column name.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        # Calculate churn rate for each service
        service_churn = {}
        for col in service_cols:
            if col in df.columns:
                service_churn[col] = df.groupby(col)[target_col].mean()

        fig, ax = plt.subplots(figsize=(14, 8))

        # Prepare data for grouped bar plot
        x = np.arange(len(service_cols))
        width = 0.35

        yes_rates = []
        no_rates = []

        for col in service_cols:
            if col in service_churn:
                rates = service_churn[col]
                yes_rates.append(rates.get("Yes", 0))
                no_rates.append(rates.get("No", 0))
            else:
                yes_rates.append(0)
                no_rates.append(0)

        ax.bar(x - width / 2, yes_rates, width, label="Has Service", color="#e74c3c")
        ax.bar(x + width / 2, no_rates, width, label="No Service", color="#3498db")

        ax.set_xlabel("Service", fontsize=12)
        ax.set_ylabel("Churn Rate", fontsize=12)
        ax.set_title("Churn Rate by Service Usage", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(service_cols, rotation=45, ha="right")
        ax.legend()
        ax.axhline(
            y=df[target_col].mean(),
            color="green",
            linestyle="--",
            alpha=0.7,
            label="Overall Churn Rate",
        )

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved service usage plot to {save_path}")

        return fig

    def generate_eda_report(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str],
        categorical_cols: List[str],
        target_col: str = "Churn",
        save_dir: Optional[str] = None,
    ) -> Dict[str, plt.Figure]:
        """
        Generate complete EDA report.

        Args:
            df: DataFrame with features.
            numerical_cols: List of numerical column names.
            categorical_cols: List of categorical column names.
            target_col: Target column name.
            save_dir: Directory to save figures.

        Returns:
            Dictionary of figures.
        """
        logger.info("Generating EDA report...")

        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)

        figures = {}

        # Target distribution
        figures["target_dist"] = self.plot_target_distribution(
            df,
            target_col,
            save_path=str(save_path / "target_distribution.png") if save_dir else None,
        )
        plt.close()

        # Numerical distributions
        if numerical_cols:
            figures["numerical_dist"] = self.plot_numerical_distributions(
                df,
                numerical_cols,
                target_col,
                save_path=str(save_path / "numerical_distributions.png") if save_dir else None,
            )
            plt.close()

            # Correlation matrix
            figures["correlation"] = self.plot_correlation_matrix(
                df,
                numerical_cols,
                save_path=str(save_path / "correlation_matrix.png") if save_dir else None,
            )
            plt.close()

        # Categorical distributions
        if categorical_cols:
            figures["categorical_dist"] = self.plot_categorical_distributions(
                df,
                categorical_cols,
                target_col,
                save_path=str(save_path / "categorical_distributions.png") if save_dir else None,
            )
            plt.close()

        # Tenure analysis
        if "tenure" in df.columns:
            figures["tenure"] = self.plot_churn_by_tenure(
                df,
                "tenure",
                target_col,
                save_path=str(save_path / "churn_by_tenure.png") if save_dir else None,
            )
            plt.close()

        # Charges analysis
        if "MonthlyCharges" in df.columns:
            figures["charges"] = self.plot_churn_by_charges(
                df,
                "MonthlyCharges",
                target_col,
                save_path=str(save_path / "churn_by_charges.png") if save_dir else None,
            )
            plt.close()

        logger.info("EDA report generated successfully")
        return figures


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Uncomment to test
    # visualizer = EDAVisualizer()
    # visualizer.generate_eda_report(
    #     df, numerical_cols, categorical_cols, "Churn", "reports/figures"
    # )
