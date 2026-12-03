
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# Paths
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw/all_transfers_combined.csv"
MISSING = ROOT / "data/processed/missing_transfers.csv"

OUT = ROOT / "figures/dataset_analysis/phase_convergence"
OUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# Configuration
# ==================================================

N_PHASES = 25
PHASE_STEP = 14.4

PHASE_INDICES = range(N_PHASES)
PHASES = np.arange(N_PHASES) * PHASE_STEP

# ==================================================
# Load data
# ==================================================

print("Loading datasets...")

success = pd.read_csv(RAW)
missing = pd.read_csv(MISSING)

print(f"Converged transfers: {len(success)}")
print(f"Missing transfers: {len(missing)}")

# ==================================================
# Convert phases to integer indices
# ==================================================

def convert_phase_indices(df):

    df = df.copy()

    df["initial_phase_index"] = (
        df["initial_phase"] / PHASE_STEP
    ).round().astype(int)

    df["final_phase_index"] = (
        df["final_phase"] / PHASE_STEP
    ).round().astype(int)

    df["final_orbit_number"] = (
        df["final_orbit_number"]
    ).round().astype(int)

    return df


success = convert_phase_indices(success)
missing = convert_phase_indices(missing)

# ==================================================
# Validate phase indices
# ==================================================

for name, df in [
    ("success", success),
    ("missing", missing)
]:

    invalid = df[
        (df["initial_phase_index"] < 0) |
        (df["initial_phase_index"] >= N_PHASES) |
        (df["final_phase_index"] < 0) |
        (df["final_phase_index"] >= N_PHASES)
    ]

    if len(invalid) > 0:

        raise ValueError(
            f"{name} contains {len(invalid)} invalid phase indices."
        )

# ==================================================
# Aggregate convergence matrices
# ==================================================

print("Building phase-pair matrices...")

# Successful transfer counts
success_matrix = (
    success.groupby(
        ["initial_phase_index", "final_phase_index"]
    )
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=PHASE_INDICES,
        columns=PHASE_INDICES,
        fill_value=0
    )
)

# Failed transfer counts
failure_matrix = (
    missing.groupby(
        ["initial_phase_index", "final_phase_index"]
    )
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=PHASE_INDICES,
        columns=PHASE_INDICES,
        fill_value=0
    )
)

# Convert to NumPy arrays
S = success_matrix.to_numpy(dtype=int)
F = failure_matrix.to_numpy(dtype=int)

# Total expected transfers for each phase pair
total = S + F

# Convergence percentage
percentage = np.divide(
    100 * S,
    total,
    out=np.zeros_like(S, dtype=float),
    where=total > 0
)

# ==================================================
# Aggregate convergence heatmap
# ==================================================

print("Plotting aggregate convergence...")

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(
    percentage,
    origin="lower",
    aspect="equal",
    interpolation="nearest",
    extent=[
        -0.5,
        N_PHASES - 0.5,
        -0.5,
        N_PHASES - 0.5
    ],
    vmin=0,
    vmax=100,
    cmap="viridis"
)

ax.set_xlabel("Final Phase Index")
ax.set_ylabel("Initial Phase Index")

ax.set_title(
    "Aggregate Transfer Convergence (%)"
)

ax.set_xticks(np.arange(N_PHASES))
ax.set_yticks(np.arange(N_PHASES))

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Convergence (%)")

plt.tight_layout()

plt.savefig(
    OUT / "aggregate_convergence.png",
    dpi=300
)

plt.show()

# ==================================================
# Aggregate failure heatmap
# ==================================================

print("Plotting aggregate failures...")

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(
    F,
    origin="lower",
    aspect="equal",
    interpolation="nearest",
    extent=[
        -0.5,
        N_PHASES - 0.5,
        -0.5,
        N_PHASES - 0.5
    ],
    cmap="magma"
)

ax.set_xlabel("Final Phase Index")
ax.set_ylabel("Initial Phase Index")

ax.set_title(
    "Aggregate Failed Transfers"
)

ax.set_xticks(np.arange(N_PHASES))
ax.set_yticks(np.arange(N_PHASES))

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of Failures")

plt.tight_layout()

plt.savefig(
    OUT / "aggregate_failures.png",
    dpi=300
)

plt.show()

# ==================================================
# Phase-pair summary
# ==================================================

print("Creating phase-pair summary...")

summary = pd.DataFrame({
    "initial_phase": np.repeat(PHASES, N_PHASES),
    "final_phase": np.tile(PHASES, N_PHASES),
    "initial_phase_index": np.repeat(
        np.arange(N_PHASES), N_PHASES
    ),
    "final_phase_index": np.tile(
        np.arange(N_PHASES), N_PHASES
    ),
    "successful_transfers": S.flatten(),
    "failed_transfers": F.flatten(),
    "total_transfers": total.flatten(),
    "convergence_percentage": percentage.flatten()
})

summary.to_csv(
    OUT / "phase_pair_summary.csv",
    index=False
)

# ==================================================
# Print worst phase pairs
# ==================================================

print("\nLowest convergence phase pairs:")

print(
    summary.sort_values(
        "convergence_percentage",
        ascending=True
    )
    .head(20)
    .to_string(index=False)
)

# ==================================================
# Final statistics
# ==================================================

print("\n========================================")
print("PHASE CONVERGENCE ANALYSIS COMPLETE")
print("========================================")

print(f"Successful transfers: {S.sum()}")
print(f"Failed transfers: {F.sum()}")
print(f"Expected transfers: {total.sum()}")

print(
    f"Overall convergence: "
    f"{100*S.sum()/total.sum():.2f}%"
)

print("\nSaved results to:")
print(OUT)

print("\nGenerated files:")
print("  aggregate_convergence.png")
print("  aggregate_failures.png")
print("  phase_pair_summary.csv")
