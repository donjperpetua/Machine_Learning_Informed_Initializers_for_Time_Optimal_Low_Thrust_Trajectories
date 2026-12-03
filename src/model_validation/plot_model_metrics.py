from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MODEL_FILES = {
    "Baseline": ROOT / "models" / "metrics.csv",
    "16 features (states)": ROOT / "models" / "metrics_16features_states.csv",
    "8 features (orbit/phase)": ROOT / "models" / "metrics_8features_orbit_phase.csv",
}
OUT_DIR = ROOT / "results/model_validation" / "model_metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOWER_IS_BETTER = {
    "loss", "mse", "rmse", "mae", "error", "time", "seconds",
    "duration", "residual", "deviation",
}
HIGHER_IS_BETTER = {"r2", "r_squared", "accuracy", "score", "explained_variance"}


def metric_direction(metric_name):
    name = metric_name.lower().replace("-", "_").replace(" ", "_")
    if any(token in name for token in LOWER_IS_BETTER):
        return "lower"
    if any(token in name for token in HIGHER_IS_BETTER):
        return "higher"
    return "unknown"


def load_metrics():
    frames = []

    for model_name, path in MODEL_FILES.items():
        if not path.exists():
            warnings.warn(f"Metrics file not found: {path}")
            continue

        metrics_df = pd.read_csv(path)
        if metrics_df.empty:
            warnings.warn(f"Metrics file is empty: {path}")
            continue

        metrics_df.columns = [str(column).strip() for column in metrics_df.columns]
        metrics_df.insert(0, "model", model_name)
        frames.append(metrics_df)

        print(f"Loaded {path.name}: {len(metrics_df)} row(s)")
        print(f"  Columns: {list(metrics_df.columns[1:])}")

    if not frames:
        raise FileNotFoundError(
            "No metrics CSVs found. Check the paths in MODEL_FILES."
        )

    return pd.concat(frames, ignore_index=True, sort=False)


def numeric_metric_columns(df):
    excluded = {"model", "epoch", "iteration", "step", "fold", "seed"}
    metric_columns = []

    for column in df.columns:
        if column.lower() in excluded:
            continue

        numeric_values = pd.to_numeric(df[column], errors="coerce")
        if numeric_values.notna().any():
            df[column] = numeric_values
            metric_columns.append(column)

    return metric_columns


def plot_metric_comparisons(df, metrics):
    # Mean across repeated rows/folds, if applicable.
    grouped = df.groupby("model", sort=False)[metrics].mean(numeric_only=True)
    grouped.to_csv(OUT_DIR / "model_metric_means.csv")

    # Individual comparison plots.
    for metric in metrics:
        values = grouped[metric].dropna()

        if values.empty or values.nunique() <= 1:
            continue

        fig, ax = plt.subplots(figsize=(8, 4.8))
        values.plot(kind="bar", ax=ax)
        ax.set_title(f"Model comparison: {metric}")
        ax.set_ylabel(metric)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", metric)
        fig.savefig(OUT_DIR / f"{safe_name}_comparison.png", dpi=300)
        plt.close(fig)

    # Relative normalized heatmap: 1 means best for recognized metrics.
    normalized = grouped.copy().astype(float)

    for column in normalized.columns:
        low = normalized[column].min()
        high = normalized[column].max()

        if pd.isna(low) or pd.isna(high) or np.isclose(low, high):
            normalized[column] = np.nan
            continue

        normalized[column] = (normalized[column] - low) / (high - low)

        if metric_direction(column) == "lower":
            normalized[column] = 1.0 - normalized[column]

    normalized = normalized.dropna(axis=1, how="all")

    if not normalized.empty:
        fig, ax = plt.subplots(
            figsize=(max(8, 1.15 * len(normalized.columns)),
                    max(3.5, 0.8 * len(normalized.index)))
        )
        image = ax.imshow(normalized.values, aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(
            range(len(normalized.columns)),
            normalized.columns,
            rotation=45,
            ha="right",
        )
        ax.set_yticks(range(len(normalized.index)), normalized.index)
        ax.set_title("Normalized metrics (1 = best for recognized metrics)")
        fig.colorbar(image, ax=ax, label="Relative score")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "normalized_metrics_heatmap.png", dpi=300)
        plt.close(fig)


def plot_learning_curves(df):
    # Only creates curves if the CSVs contain epoch/iteration-wise records.
    x_column = next(
        (column for column in df.columns
         if column.lower() in {"epoch", "iteration", "step"}),
        None,
    )

    if x_column is None:
        print("No epoch/iteration column found; skipping learning curves.")
        return

    excluded = {"model", "epoch", "iteration", "step", "fold", "seed"}
    metrics = [
        column for column in df.columns
        if column.lower() not in excluded
        and pd.to_numeric(df[column], errors="coerce").notna().any()
    ]

    for metric in metrics:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        plotted = False

        for model_name, subset in df.groupby("model", sort=False):
            subset = subset.sort_values(x_column)
            x = pd.to_numeric(subset[x_column], errors="coerce")
            y = pd.to_numeric(subset[metric], errors="coerce")
            valid = x.notna() & y.notna()

            if valid.sum() > 1:
                ax.plot(x[valid], y[valid], label=model_name)
                plotted = True

        if plotted:
            ax.set_xlabel(x_column.capitalize())
            ax.set_ylabel(metric)
            ax.set_title(f"Learning curve: {metric}")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()

            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", metric)
            fig.savefig(OUT_DIR / f"learning_curve_{safe_name}.png", dpi=300)

        plt.close(fig)


def main():
    df = load_metrics()
    df.to_csv(OUT_DIR / "combined_metrics.csv", index=False)

    metrics = numeric_metric_columns(df)
    if not metrics:
        raise ValueError("No numeric metric columns found in the metrics CSVs.")

    print(f"Numeric metrics detected: {metrics}")
    plot_metric_comparisons(df, metrics)
    plot_learning_curves(df)

    print(f"Plots and combined tables saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()