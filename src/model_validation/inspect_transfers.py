"""Inspect diffusion guesses in the Earth-Moon rotating frame.

Dynamics and units follow Dynamics/CR3BP_TO.m and ML_project/ml_output_validation.m.
Each invocation saves results in a new directory below --out.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
MU = 1.215058560962404e-2
LU_KM = 389703.0
TU_S = 382981.0
INITIAL = [f"X0_{i}" for i in range(1, 7)]
TARGET = [f"Xf_{i}" for i in range(1, 7)]
COSTATES = [f"predicted_costate_{i}" for i in range(1, 8)]


def dynamics(t, state, exhaust, thrust):
    r, v, mass = state[:3], state[3:6], state[6]
    lr, lv = state[7:10], state[10:13]
    norm_lv = np.linalg.norm(lv)
    if mass <= 0 or norm_lv == 0:
        raise ValueError("Undefined thrust direction or depleted mass")
    control = -(thrust / mass) * lv / norm_lv
    gradient = np.array([r[0], r[1], 0.0])
    hessian = np.diag([1., 1., 0.])
    for center, weight in ((-MU, 1 - MU), (1 - MU, MU)):
        offset = r - [center, 0, 0]
        radius = np.linalg.norm(offset)
        if radius == 0:
            raise ValueError("Reached a primary singularity")
        gravity = weight / radius**3
        gradient -= gravity * offset
        hessian += gravity * (3 * np.outer(offset, offset) / radius**2 - np.eye(3))
    acceleration = gradient + [2 * v[1], -2 * v[0], 0] + control
    dlv = -lr + [2 * lv[1], -2 * lv[0], 0]
    return np.r_[v, acceleration, -thrust / exhaust, -hessian @ lv,
                 dlv, lv @ control / mass]


def propagate(row):
    start = row[INITIAL].to_numpy(dtype=float)
    target = row[TARGET].to_numpy(dtype=float)
    initial = np.r_[start, 1., row[COSTATES].to_numpy(dtype=float)]
    tof, exhaust, thrust = map(float, row[["predicted_time_of_flight", "c_n", "T_n"]])
    if not np.isfinite(np.r_[target, initial, tof, exhaust, thrust]).all():
        raise ValueError("Nonfinite input")
    if min(tof, exhaust, thrust) <= 0 or tof * thrust >= exhaust:
        raise ValueError("Invalid flight time, engine settings, or final mass")
    sol = solve_ivp(dynamics, (0, tof), initial, args=(exhaust, thrust), method="DOP853",
                    t_eval=np.linspace(0, tof, 301), rtol=1e-11, atol=1e-12)
    if not sol.success:
        raise ValueError(sol.message)
    error = sol.y[:6, -1] - target
    return sol.y[:3], np.linalg.norm(error[:3]) * LU_KM, np.linalg.norm(error[3:]) * LU_KM / TU_S


def inspect(args):
    frame = pd.read_csv(args.input)
    required = INITIAL + TARGET + COSTATES + ["predicted_time_of_flight", "T_n", "c_n"]
    missing = sorted(set(required) - set(frame))
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    key = next((c for c in ("candidate_row_index", "dataset_row_index") if c in frame), None)
    if key is None:
        if "sample_id" in frame:
            raise ValueError("Sampled input needs candidate_row_index or dataset_row_index")
        key = "input_row"
        frame[key] = frame.index
    if frame.empty or frame[key].isna().any():
        raise ValueError("Expected at least one transfer and a valid ID on every row")
    groups = frame.groupby(key, sort=False)
    directory = args.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True)
    print(f"Saving inspection to {directory}", flush=True)
    with (directory / "summary.csv").open("w", newline="") as stream:
        fields = ["transfer_id", "sample_id", "input_row", "tof_TU", "status",
                  "position_miss_km", "velocity_miss_km_s", "message"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for number, (transfer, group) in enumerate(groups, start=1):
            if number > args.limit:
                break
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(projection="3d")
            for index, row in group.head(args.samples_per_transfer).iterrows():
                sample = row.get("sample_id", 0)
                result = dict(transfer_id=transfer, sample_id=sample, input_row=index,
                              tof_TU=row.predicted_time_of_flight)
                try:
                    xyz, pos, vel = propagate(row)
                    result.update(status="propagated", position_miss_km=pos, velocity_miss_km_s=vel)
                    line, = ax.plot(*xyz, label=f"Sample {sample}")
                    ax.scatter(*xyz[:, -1], marker="x", color=line.get_color())
                except (ValueError, ArithmeticError) as exc:
                    result.update(status="failed", message=str(exc))
                writer.writerow(result)
                stream.flush()
            first = group.iloc[0]
            for cols, symbol, label in ((INITIAL, "o", "Departure"), (TARGET, "*", "Arrival target")):
                point = first[cols[:3]].to_numpy(dtype=float)
                if np.isfinite(point).all():
                    ax.scatter(*point, marker=symbol, s=65, label=label)
            ax.set(title=f"Transfer {transfer}   |   x marks propagated endpoint",
                   xlabel="x (LU)", ylabel="y (LU)", zlabel="z (LU)")
            ax.set_aspect("equal")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(directory / f"transfer_{number:03}.png", dpi=150)
            plt.close(fig)
            print(f"Inspected transfer {transfer}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "guesses.csv")
    parser.add_argument("--out", type=Path, default=HERE / "inspection")
    parser.add_argument("--limit", type=int, default=3, help="Maximum distinct transfers, in CSV order")
    parser.add_argument("--samples-per-transfer", type=int, default=1, help="Maximum guesses per transfer")
    args = parser.parse_args()
    if min(args.limit, args.samples_per_transfer) <= 0:
        parser.error("Both limits must be positive")
    inspect(args)
