"""Plot transfer coverage and the cost of checking all draws in each budget."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot(run):
    summary = pd.read_csv(run / "summary.csv")
    seeds = pd.read_csv(run / "coverage_by_seed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    left, right = axes
    for seed, frame in seeds.groupby("seed"):
        left.plot(frame.draw_budget, 100 * frame.coverage, alpha=.50, marker=".", label=f"Seed {seed}")
    left.plot(summary.draw_budget, 100 * summary.coverage, color="black", marker="o", label="Pooled")
    left.set(ylabel="Transfer coverage (%)", ylim=(0, 103), title="At least one verified solution")
    left.legend(fontsize=8)
    right.plot(summary.draw_budget, summary.mean_serial_solver_seconds_per_case, color="#306777", marker="o")
    right.set(ylabel="Summed solve and replay time (s per transfer)", title="Cost of checking every draw")
    for ax in axes:
        ax.set(xlabel="Individual diffusion draws", xticks=summary.draw_budget)
        ax.grid(alpha=.2)
    fig.savefig(run/"coverage.png", dpi=170)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed individual_draws results directory")
    plot(parser.parse_args().run)
