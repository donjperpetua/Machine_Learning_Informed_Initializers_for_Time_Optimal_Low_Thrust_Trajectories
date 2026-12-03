
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data/raw/all_transfers_combined.csv"
OUTPUT = ROOT / "data/processed/missing_transfers.csv"

INITIAL_ORBIT = 12
FINAL_ORBITS = range(1, 51)

PHASE_STEP = 14.4
N_PHASES = 25

df = pd.read_csv(INPUT)

print(f"Loaded {len(df)} converged transfers")

# --------------------------------------------------
# Canonicalize observed transfers
# --------------------------------------------------

observed = df[
    [
        "initial_orbit_number",
        "final_orbit_number",
        "initial_phase",
        "final_phase",
    ]
].copy()

observed["initial_orbit_number"] = (
    observed["initial_orbit_number"].round().astype(int)
)

observed["final_orbit_number"] = (
    observed["final_orbit_number"].round().astype(int)
)

observed["initial_phase_index"] = (
    observed["initial_phase"] / PHASE_STEP
).round().astype(int)

observed["final_phase_index"] = (
    observed["final_phase"] / PHASE_STEP
).round().astype(int)

observed = observed.drop(
    columns=["initial_phase", "final_phase"]
)

observed = observed.drop_duplicates()

# --------------------------------------------------
# Expected transfer grid
# --------------------------------------------------

expected = pd.MultiIndex.from_product(
    [
        [INITIAL_ORBIT],
        FINAL_ORBITS,
        range(N_PHASES),
        range(N_PHASES),
    ],
    names=[
        "initial_orbit_number",
        "final_orbit_number",
        "initial_phase_index",
        "final_phase_index",
    ],
).to_frame(index=False)

# --------------------------------------------------
# Find missing transfers
# --------------------------------------------------

keys = [
    "initial_orbit_number",
    "final_orbit_number",
    "initial_phase_index",
    "final_phase_index",
]

missing = expected.merge(
    observed,
    on=keys,
    how="left",
    indicator=True,
)

missing = missing[missing["_merge"] == "left_only"]
missing = missing.drop(columns="_merge")

# Convert indices back to phases
missing["initial_phase"] = (
    missing["initial_phase_index"] * PHASE_STEP
)

missing["final_phase"] = (
    missing["final_phase_index"] * PHASE_STEP
)

# --------------------------------------------------
# Statistics
# --------------------------------------------------

print("\nExpected:", len(expected))
print("Observed unique:", len(observed))
print("Missing:", len(missing))

print("\nMissing by final orbit:")
print(
    missing.groupby("final_orbit_number")
    .size()
    .to_string()
)

# --------------------------------------------------
# Save
# --------------------------------------------------

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

missing.to_csv(OUTPUT, index=False)

print(f"\nSaved to:\n{OUTPUT}")
