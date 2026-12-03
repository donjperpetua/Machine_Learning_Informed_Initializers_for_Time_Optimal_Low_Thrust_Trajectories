"""Refine MLP seeds, replay the verified transfers, and animate them together."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import warnings
import pandas as pd
import numpy as np
from src.dynamics.cr3bp import PIPELINE, OUT, positive, path, LU, TU
from src.transfers.shooting import residual, shoot
from src.model_validation.ml_output_validation import inputs
from src.dynamics.video import render

PREFERRED = ["I012_IP029_F025_FP005", "I012_IP101_F025_FP022", "I012_IP302_F025_FP014"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input", type=Path, default=PIPELINE / "data/predictions/test_predictions.csv"
    )
    p.add_argument(
        "--verified",
        type=Path,
        default=PIPELINE / "data/predictions/ml_optimizer_verification.csv",
    )
    p.add_argument("--count", type=positive, default=20)
    p.add_argument("--pair", type=positive, nargs=2, default=[12, 25])
    p.add_argument("--all-pairs", action="store_true")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--raw-seeds", action="store_true")
    p.add_argument("--frames", type=positive, default=144)
    p.add_argument("--fps", type=positive, default=24)
    p.add_argument("--max-evaluations", type=positive, default=10000)
    p.add_argument("--output", type=Path, default=OUT / "ML_Seeded_Transfers.mp4")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    if a.frames < 2:
        p.error("At least two frames required")
    df = pd.read_csv(a.input).set_index("transfer_name")
    if not df.index.is_unique:
        raise ValueError("Expected one prediction per transfer name")
    if a.ids:
        names = a.ids
    else:
        v = pd.read_csv(a.verified)
        eligible = v[
            v.optimizer_converged.eq(1)
            & v.propagation_success.eq(1)
            & v.transfer_name.isin(df.index)
        ]
        if not a.all_pairs:
            eligible = eligible[
                eligible.initial_orbit_number.eq(a.pair[0])
                & eligible.final_orbit_number.eq(a.pair[1])
            ]
        names = list(
            dict.fromkeys(
                [k for k in PREFERRED if k in set(eligible.transfer_name)]
                + eligible.transfer_name.tolist()
            )
        )
    paths = []
    targets = []
    labels = []
    raw = []
    metrics = []
    for name in names:
        row = df.loc[name]
        x, goal, seed, c, t = inputs(row)
        try:
            r = shoot(x, goal, seed, c, t, maxeval=a.max_evaluations)
            if not r.accepted:
                raise ValueError(f"Shooting residual {np.linalg.norm(r.fun):g}")
            y = path(x, r.x, c, t, a.frames)
            err = y[-1, :6] - goal
            if np.linalg.norm(err) >= 1e-6:
                raise ValueError("Endpoint replay outside tolerance")
            if a.raw_seeds:
                raw.append(path(x, seed, c, t, a.frames)[:, :3])
            paths.append(y[:, :3])
            targets.append(goal[:3])
            labels.append(f"{row.initial_phase:g} to {row.final_phase:g} deg")
            metrics.append(
                dict(
                    TransferID=name,
                    SeedResidual=np.linalg.norm(residual(x, goal, seed, c, t)),
                    RefinedResidual=np.linalg.norm(r.fun),
                    FlightTime_days=r.x[-1] * TU / 86400,
                    PositionMiss_km=np.linalg.norm(err[:3]) * LU,
                )
            )
        except (ValueError, ArithmeticError) as exc:
            if a.ids:
                raise
            warnings.warn(f"Skipping {name}: {exc}")
        if not a.ids and len(paths) == a.count:
            break
    if not paths:
        raise ValueError("No verified trajectories among the selected seeds")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(a.output.with_suffix(".csv"), index=False)
    render(
        paths,
        targets,
        labels,
        None if a.show else a.output,
        a.fps,
        "ML-seeded transfers over fractional flight time",
        raw=raw,
    )


if __name__ == "__main__":
    main()
