
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw/all_transfers_combined.csv"
MISSING = ROOT / "data/processed/missing_transfers.csv"
OUT = ROOT / "figures/dataset_analysis"

OUT.mkdir(parents=True, exist_ok=True)

PHASE_STEP = 14.4
N_PHASES = 25
N_ORBITS = 50

# --------------------------------------------------
# Read data
# --------------------------------------------------

success = pd.read_csv(RAW)
missing = pd.read_csv(MISSING)

# --------------------------------------------------
# Phase-pair index
# --------------------------------------------------

def phase_pair_index(df):

    initial_idx = (
        df["initial_phase"] / PHASE_STEP
    ).round().astype(int)

    final_idx = (
        df["final_phase"] / PHASE_STEP
    ).round().astype(int)

    return initial_idx * N_PHASES + final_idx

success["phase_pair"] = phase_pair_index(success)
missing["phase_pair"] = phase_pair_index(missing)

# --------------------------------------------------
# Build convergence matrix
# --------------------------------------------------

# Rows = final orbit number
# Columns = phase-pair combinations
# 1 = converged
# 0 = missing

convergence = np.zeros(
    (N_ORBITS, N_PHASES**2)
)

for _, row in success.iterrows():

    orbit = int(row["final_orbit_number"])
    phase_pair = int(row["phase_pair"])

    convergence[orbit-1, phase_pair] = 1

# --------------------------------------------------
# Plot convergence map
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(16, 8))

im = ax.imshow(
    convergence,
    origin="lower",
    aspect="auto",
    interpolation="nearest",
    extent=[0, N_PHASES**2, 0.5, N_ORBITS+0.5],
    vmin=0,
    vmax=1,
)

ax.set_xlabel("Phase Pair Index")
ax.set_ylabel("Final Orbit Number")

ax.set_title("CR3BP Transfer Convergence Map")

cbar = fig.colorbar(im, ax=ax)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["Missing", "Converged"])

ax.set_yticks(np.arange(1, N_ORBITS+1, 2))

plt.tight_layout()

plt.savefig(
    OUT / "convergence_map.png",
    dpi=300
)

plt.show()

# --------------------------------------------------
# Failure count by final orbit
# --------------------------------------------------

failures = (
    missing.groupby("final_orbit_number")
    .size()
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.bar(
    failures.index,
    failures.values
)

ax.set_xlabel("Final Orbit Number")
ax.set_ylabel("Missing Transfers")

ax.set_title("Nonconverged Transfers by Final Orbit")

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUT / "failures_by_orbit.png",
    dpi=300
)

plt.show()
