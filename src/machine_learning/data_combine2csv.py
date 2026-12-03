"""Combine archived phase files in numeric phase order into the pipeline CSV."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import numpy as np
import pandas as pd
from src.machine_learning.archive import phase_files, records
from src.dynamics.cr3bp import ARCHIVE, OUT, X0, XF, TARGETS

SCALARS = "initial_phase final_phase initial_orbit_number final_orbit_number initial_jacobi final_jacobi initial_Az final_Az".split()


def combine(directory, dest, prefix="50_EML1S_12_EML2S_"):
    rows = []
    skipped = 0
    for file in phase_files(directory, prefix):
        for i, r in enumerate(records(file), 1):
            try:
                row = dict(
                    source_file=file.name, transfer_name=r.get("name", f"Transfer_{i}")
                )
                row.update({k: float(r[k]) for k in SCALARS})
                for key, cols in (("X0", X0), ("Xf", XF), ("costates", TARGETS[:-1])):
                    row.update(
                        zip(cols, np.asarray(r[key], float).ravel(), strict=True)
                    )
                row.update({k: float(r[k]) for k in ("time_of_flight", "c_n", "T_n")})
                row.update(converged=r.get("converged", np.nan), transfer_index=i)
                rows.append(row)
            except (KeyError, TypeError, ValueError):
                skipped += 1
    if not rows:
        raise ValueError("No valid transfer records")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"Wrote {len(rows)} records to {dest}; skipped {skipped}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=ARCHIVE)
    p.add_argument("--prefix", default="50_EML1S_12_EML2S_")
    p.add_argument("--output", type=Path, default=OUT / "all_transfers_combined.csv")
    a = p.parse_args()
    combine(a.directory, a.output, a.prefix)
