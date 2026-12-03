"""Refine predicted costates and flight time and independently replay successful solves."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from config import PREDICTION_PATH
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.transfers.shooting import shoot, residual
from src.dynamics.cr3bp import (
    PIPELINE,
    OUT,
    TARGETS,
    X0,
    XF,
    LU,
    TU,
    path,
    positive,
)


def inputs(row):
    return (
        row[X0].to_numpy(float),
        row[XF].to_numpy(float),
        row[["predicted_" + k for k in TARGETS]].to_numpy(float),
        float(row.c_n),
        float(row.T_n),
    )


from src.dynamics.cr3bp import shooting_deadline
from time import monotonic


def validate_case(row, idx, maxeval, on_replay=None, timeout_seconds=None):
    keys = (
        "transfer_name",
        "transfer_index",
        "initial_orbit_number",
        "final_orbit_number",
        "initial_phase",
        "final_phase",
        "candidate_row_index",
        "sample_id",
    )
    r = {k: row[k] for k in keys if k in row}
    numeric = "ML_initial_residual ML_initial_residual_norm exitflag optimizer_iterations optimizer_function_count optimizer_residual_norm predicted_TOF optimized_TOF actual_TOF ML_TOF_error optimized_TOF_error ML_costate_RMSE optimized_costate_RMSE terminal_position_error_km terminal_velocity_error_km_s".split()
    r.update(dict.fromkeys(numeric, np.nan))
    r.update(optimizer_converged=False, propagation_success=False, verified=False, error_message="")
    token = shooting_deadline.set(monotonic() + timeout_seconds if timeout_seconds else None)
    try:
        x, goal, seed, c, t = inputs(row)
        actual = np.array([row.get("actual_" + k, np.nan) for k in TARGETS])
        r.update(
            predicted_TOF=seed[-1],
            actual_TOF=actual[-1],
            ML_TOF_error=seed[-1] - actual[-1],
            ML_costate_RMSE=np.mean((seed[:7] - actual[:7]) ** 2) ** 0.5,
        )
        norm = np.linalg.norm(residual(x, goal, seed, c, t))
        r.update(ML_initial_residual=norm, ML_initial_residual_norm=norm)
        sol = shoot(x, goal, seed, c, t, maxeval=maxeval)
        q = sol.x
        r.update(
            exitflag=sol.status,
            optimizer_converged=sol.accepted,
            optimizer_iterations=sol.trials,
            optimizer_function_count=sol.nfev,
            optimizer_residual_norm=np.linalg.norm(sol.fun),
            optimized_TOF=q[-1],
            optimized_TOF_error=q[-1] - actual[-1],
            optimized_costate_RMSE=np.mean((q[:7] - actual[:7]) ** 2) ** 0.5,
        )
        r.update({f"refined_costate_{i+1}": v for i,v in enumerate(q[:7])})
        if sol.accepted:
            # Replay at the tighter path integration tolerance before counting the refined guess as
            # verified.
            history = path(x, q, c, t)
            endpoint = history[-1, :6] - goal
            replay = np.r_[endpoint, np.linalg.norm(history[-1, 7:13]) - 1, history[-1, 13]]
            r["replay_residual_norm"] = np.linalg.norm(replay)
            r["verified"] = r["replay_residual_norm"] < 1e-6
            if on_replay is not None and r["verified"]:
                on_replay(idx, row, q, history)
            r.update(
                propagation_success=True,
                terminal_position_error_km=np.linalg.norm(endpoint[:3]) * LU,
                terminal_velocity_error_km_s=np.linalg.norm(endpoint[3:]) * LU / TU,
            )
    except (KeyError, ValueError, ArithmeticError, TimeoutError) as exc:
        r["error_message"] = str(exc)
    finally:
        shooting_deadline.reset(token)
    return r


def validate(frame, dest, maxeval, on_replay=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for idx, row in frame.iterrows():
        r = validate_case(row, idx, maxeval, on_replay)
        results.append(r)
        if len(results) % 25 == 0 or len(results) == len(frame):
            pd.DataFrame(results).to_csv(dest, index=False)
    return pd.DataFrame(results)


def plots(df, out):
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ax[0, 0].scatter(df.ML_initial_residual, df.optimizer_residual_norm, s=12)
    lo, hi = ax[0, 0].get_xlim()
    ax[0, 0].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[0, 0].set(xlabel="Seed shooting residual", ylabel="Refined shooting residual")
    ax[0, 1].hist(df.loc[df.optimizer_converged, "optimizer_iterations"].dropna())
    ax[0, 1].set(xlabel="Optimizer trial iterations", ylabel="Converged transfers")
    ax[1, 0].hist(df.terminal_position_error_km.dropna())
    ax[1, 0].set(xlabel="Terminal position error (km)", ylabel="Transfers")
    ax[1, 1].scatter(df.ML_costate_RMSE, df.optimized_costate_RMSE, s=8)
    ax[1, 1].set(xlabel="Seed costate RMSE", ylabel="Optimized costate RMSE")
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        default=PREDICTION_PATH,
    )
    p.add_argument("--output", type=Path, default=PIPELINE / "results/model_validation/ml_output_validation.csv")
    p.add_argument("--limit", type=positive)
    p.add_argument("--max-evaluations", type=positive, default=10000)
    a = p.parse_args()
    df = pd.read_csv(a.input, nrows=a.limit)
    if df.empty:
        raise ValueError("No predictions")
    required = [*X0, *XF, "c_n", "T_n", *["predicted_" + k for k in TARGETS]]
    missing = [name for name in required if name not in df]
    if missing:
        p.error("Prediction CSV is missing required columns: " + ", ".join(missing))
    results = validate(df, a.output, a.max_evaluations)
    plots(results, a.output.with_suffix(".png"))
    print(
        f"{results.optimizer_converged.sum()}/{len(df)} converged; {results.verified.sum()}/{len(df)} verified by replay"
    )


if __name__ == "__main__":
    main()
