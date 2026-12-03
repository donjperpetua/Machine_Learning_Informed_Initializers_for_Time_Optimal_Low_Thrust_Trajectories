"""
Evaluate ML costate predictions as initial guesses for fsolve.

Run from the project root:
    python src/model_validation/evaluate_optimizer_predictions.py

Inputs:
    data/predictions/ml_optimizer_verification.csv
    data/predictions/ml_optimizer_verification_16features_orbit_phase.csv
    data/predictions/ml_optimizer_verification_8features_orbit_phase.csv

Outputs:
    figures/optimizer_evaluation/summary_metrics.csv
    figures/optimizer_evaluation/transfer_metrics_combined.csv
    figures/optimizer_evaluation/*.png
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PREDICTION_DIR = ROOT / "data" / "predictions"
OUT_DIR = ROOT / "results/model_validation" / "optimizer_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Baseline": PREDICTION_DIR / "ml_optimizer_verification.csv",
    "16 features (orbit/phase)": PREDICTION_DIR / "ml_optimizer_verification_16features_orbit_phase.csv",
    "8 features (orbit/phase)": PREDICTION_DIR / "ml_optimizer_verification_8features_orbit_phase.csv",
}

REQUIRED_COLUMNS = [
    "transfer_name", "exitflag", "optimizer_iterations",
    "optimizer_function_count", "optimizer_residual_norm",
    "optimizer_converged", "ML_initial_residual_norm",
    "predicted_TOF", "optimized_TOF", "actual_TOF",
    "ML_TOF_error", "optimized_TOF_error", "ML_costate_RMSE",
    "optimized_costate_RMSE", "terminal_position_error_km",
    "terminal_velocity_error_km_s", "propagation_success",
]

def as_bool(series):
    """Convert common CSV boolean encodings to nullable Boolean values."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    mapping = {
        "true": True, "1": True, "yes": True,
        "false": False, "0": False, "no": False,
    }
    return series.astype(str).str.strip().str.lower().map(mapping).astype("boolean")


def load_all():
    frames = []

    for label, path in FILES.items():
        if not path.exists():
            warnings.warn(f"File not found; skipping: {path}")
            continue

        df = pd.read_csv(path)

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            warnings.warn(f"{path.name} is missing columns: {missing}")

        df["model"] = label

        for col in df.columns:
            if col not in {"transfer_name", "error_message", "model"}:
                converted = pd.to_numeric(df[col], errors="coerce")

                if converted.notna().any():
                    df[col] = converted

        for col in ["optimizer_converged", "propagation_success"]:
            if col in df:
                df[col] = as_bool(df[col])

        frames.append(df)
        print(f"Loaded {path.name}: {len(df)} transfers")

    if not frames:
        raise FileNotFoundError(
            f"No prediction CSVs found in {PREDICTION_DIR}"
        )

    return pd.concat(frames, ignore_index=True, sort=False)


def safe_mean(series):
    x = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return x.mean()

def summarize(df):
    rows = []
    for model, g in df.groupby("model", sort=False):
        converged = g["optimizer_converged"].eq(True) if "optimizer_converged" in g else pd.Series(False, index=g.index)
        propagated = g["propagation_success"].eq(True) if "propagation_success" in g else pd.Series(False, index=g.index)
        n = len(g)
        n_conv = int(converged.sum())
        n_prop = int(propagated.sum())

        row = {
            "model": model,
            "total_transfers": n,
            "optimizer_converged": n_conv,
            "optimizer_convergence_rate_pct": 100 * n_conv / n if n else np.nan,
            "propagation_successes": n_prop,
            "propagation_success_rate_pct": 100 * n_prop / n if n else np.nan,
            "both_optimizer_and_propagation_success": int((converged & propagated).sum()),
            "joint_success_rate_pct": 100 * (converged & propagated).sum() / n if n else np.nan,
        }

        # Overall statistics and statistics conditional on convergence.
        numeric_metrics = [
            "ML_initial_residual_norm", "optimizer_iterations",
            "optimizer_function_count", "optimizer_residual_norm",
            "predicted_TOF", "optimized_TOF", "actual_TOF",
            "ML_TOF_error", "optimized_TOF_error", "ML_costate_RMSE",
            "optimized_costate_RMSE", "terminal_position_error_km",
            "terminal_velocity_error_km_s",
        ]
        for col in numeric_metrics:
            if col not in g:
                continue
            values = pd.to_numeric(g[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            row[f"{col}_mean_all"] = values.mean()
            row[f"{col}_median_all"] = values.median()
            row[f"{col}_std_all"] = values.std()
            if converged.any():
                vc = values[converged]
                row[f"{col}_mean_converged"] = vc.mean()
                row[f"{col}_median_converged"] = vc.median()

        # Initial function value f(x0) = 1/2 ||r(x0)||^2 (least-squares convention).
        if "ML_initial_residual_norm" in g:
            r0 = pd.to_numeric(g["ML_initial_residual_norm"], errors="coerce")
            row["initial_objective_half_r2_mean"] = (0.5 * r0**2).mean()
            row["initial_objective_r2_mean"] = (r0**2).mean()

        # Exit flags and error counts.
        if "exitflag" in g:
            row["exitflag_nonpositive_count"] = int((pd.to_numeric(g["exitflag"], errors="coerce") <= 0).sum())
        if "error_message" in g:
            row["nonempty_error_message_count"] = int(
                g["error_message"].fillna("").astype(str).str.strip().ne("").sum()
            )
        rows.append(row)

    return pd.DataFrame(rows)

def plot_metric(summary, column, ylabel, filename, title=None):
    if column not in summary:
        return
    values = pd.to_numeric(summary[column], errors="coerce")
    if values.notna().sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(summary["model"], values)
    ax.set_ylabel(ylabel)
    ax.set_title(title or column.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=300)
    plt.close(fig)

def plot_transfer_distributions(df):
    plots = [
        ("optimizer_iterations", "fsolve iterations", "iterations_distribution.png"),
        ("optimizer_function_count", "Function evaluations", "function_count_distribution.png"),
        ("ML_initial_residual_norm", "Initial residual norm", "initial_residual_distribution.png"),
        ("optimizer_residual_norm", "Final residual norm", "final_residual_distribution.png"),
        ("terminal_position_error_km", "Terminal position error (km)", "position_error_distribution.png"),
        ("terminal_velocity_error_km_s", "Terminal velocity error (km/s)", "velocity_error_distribution.png"),
    ]
    for col, label, filename in plots:
        if col not in df:
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        for model, g in df.groupby("model", sort=False):
            values = pd.to_numeric(g[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(values):
                ax.hist(values, bins=30, alpha=0.45, label=model)
        ax.set_xlabel(label)
        ax.set_ylabel("Transfer count")
        ax.set_title(f"Distribution: {label}")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT_DIR / filename, dpi=300)
        plt.close(fig)

def plot_failure_breakdown(df):
    if "exitflag" in df:
        table = df.groupby(["model", "exitflag"], dropna=False).size().unstack(fill_value=0)
        table.to_csv(OUT_DIR / "exitflag_counts.csv")
        ax = table.plot(kind="bar", figsize=(10, 5))
        ax.set_ylabel("Transfer count")
        ax.set_title("fsolve exit flag counts")
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "exitflag_counts.png", dpi=300)
        plt.close()

    if "error_message" in df:
        errors = (
            df.loc[df["error_message"].fillna("").astype(str).str.strip().ne(""),
                   ["model", "error_message"]]
            .groupby(["model", "error_message"]).size()
            .rename("count").reset_index()
        )
        errors.to_csv(OUT_DIR / "error_message_counts.csv", index=False)

def main():
    df = load_all()
    df.to_csv(OUT_DIR / "transfer_metrics_combined.csv", index=False)

    summary = summarize(df)
    summary.to_csv(OUT_DIR / "summary_metrics.csv", index=False)

    # Core comparisons.
    plot_metric(summary, "optimizer_convergence_rate_pct", "Convergence rate (%)",
                "convergence_rate.png", "fsolve convergence rate")
    plot_metric(summary, "propagation_success_rate_pct", "Propagation success (%)",
                "propagation_success_rate.png", "Propagation success rate")
    plot_metric(summary, "joint_success_rate_pct", "Joint success (%)",
                "joint_success_rate.png", "Optimizer + propagation success rate")
    plot_metric(summary, "optimizer_iterations_mean_converged", "Mean iterations",
                "mean_iterations.png", "Mean fsolve iterations (converged transfers)")
    plot_metric(summary, "optimizer_function_count_mean_converged", "Mean function evaluations",
                "mean_function_count.png", "Mean function evaluations (converged transfers)")
    plot_metric(summary, "ML_initial_residual_norm_mean_all", "Mean initial residual norm",
                "initial_residual_norm.png", "Initial residual norm")
    plot_metric(summary, "initial_objective_half_r2_mean", "Mean 1/2 ||r(x0)||^2",
                "initial_objective.png", "Initial least-squares objective")
    plot_metric(summary, "optimizer_residual_norm_mean_converged", "Mean final residual norm",
                "final_residual_norm.png", "Final residual norm (converged transfers)")
    plot_metric(summary, "terminal_position_error_km_mean_converged", "Mean position error (km)",
                "terminal_position_error.png", "Terminal position error (converged transfers)")
    plot_metric(summary, "terminal_velocity_error_km_s_mean_converged", "Mean velocity error (km/s)",
                "terminal_velocity_error.png", "Terminal velocity error (converged transfers)")

    plot_transfer_distributions(df)
    plot_failure_breakdown(df)

    print("\nOptimizer evaluation summary:")
    print(summary[[
        "model", "total_transfers", "optimizer_convergence_rate_pct",
        "propagation_success_rate_pct", "joint_success_rate_pct",
    ]].to_string(index=False))
    print(f"\nResults saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
