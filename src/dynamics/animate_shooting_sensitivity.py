"""Animate a converged transfer and state/costate perturbations at fixed flight time."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import numpy as np
import pandas as pd
from src.dynamics.cr3bp import OUT, TU, LU, AXES, integrate, positive
from src.dynamics.video import render

COMPONENTS = AXES + ["m"] + ["lambda_" + k for k in AXES + ["m"]]
REFERENCE = np.array(
    [
        0.828384494667215,
        0.0387079960393954,
        -0.0616797186631286,
        0.0313385241611352,
        0.160315057596864,
        0.0570979895901222,
        1.0,
        -0.424128046997752,
        0.0129911784502286,
        -0.147308043994391,
        -0.104652635269904,
        -0.477972130691773,
        0.378736602190030,
        0.324642535487411,
    ]
)
GOAL = np.array([1.12398914330426, -0.0998114694134352, -0.118455322200830])
TF = 1.5970604336460279
ENGINE = (40.188353183374304, 0.62729158000237795)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--components", nargs="+", choices=COMPONENTS, default=COMPONENTS[7:]
    )
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--magnitude", type=float, nargs="+", default=[0.05])
    p.add_argument("--mode", choices=["relative", "absolute"], default="relative")
    p.add_argument(
        "--offsets",
        type=Path,
        help="Numeric CSV, one case per row and one column per selected component",
    )
    p.add_argument("--frames", type=positive, default=120)
    p.add_argument("--fps", type=positive, default=24)
    p.add_argument("--output", type=Path, default=OUT / "Shooting_Sensitivity.mp4")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    idx = [COMPONENTS.index(k) for k in a.components]
    if a.frames < 2 or a.count < 0 or len(set(idx)) != len(idx):
        p.error("Invalid frames, count or duplicate components")
    if a.offsets:
        offsets = np.loadtxt(a.offsets, delimiter=",", ndmin=2)
    else:
        mag = np.array(a.magnitude)
        if mag.size not in (1, len(idx)) or (mag < 0).any():
            p.error(
                "Specify a nonnegative magnitude per component or one common magnitude"
            )
        neg = a.count // 2
        pos = a.count - neg
        sweep = np.r_[
            -np.arange(neg, 0, -1) / max(neg, 1), np.arange(1, pos + 1) / max(pos, 1)
        ]
        offsets = sweep[:, None] * np.broadcast_to(mag, (len(idx),))
    if offsets.shape[1] != len(idx) or not np.isfinite(offsets).all():
        p.error("Invalid offsets")
    offsets = np.vstack([np.zeros(len(idx)), offsets])
    if a.mode == "relative":
        scale = np.repeat(
            [
                np.linalg.norm(REFERENCE[:3]),
                np.linalg.norm(REFERENCE[3:6]),
                1.0,
                np.linalg.norm(REFERENCE[7:13]),
                abs(REFERENCE[13]),
            ],
            [3, 3, 1, 6, 1],
        )[idx]
        offsets *= scale
    times = np.linspace(0, TF, a.frames)
    paths = []
    metrics = []
    labels = []
    for i, delta in enumerate(offsets):
        state = REFERENCE.copy()
        state[idx] += delta
        y = integrate(state, TF, times, ENGINE)[:, :3]
        paths.append(y)
        label = f"Case {i}" if i else "Reference"
        labels.append(label)
        metrics.append(
            dict(
                Case=label,
                **dict(zip(["Offset_" + k for k in a.components], delta)),
                TerminalMiss_km=np.linalg.norm(y[-1] - GOAL) * LU,
            )
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(a.output.with_suffix(".csv"), index=False)
    render(
        paths,
        [GOAL],
        labels,
        None if a.show else a.output,
        a.fps,
        "Single-shooting sensitivity",
        days=times * TU / 86400,
    )


if __name__ == "__main__":
    main()
