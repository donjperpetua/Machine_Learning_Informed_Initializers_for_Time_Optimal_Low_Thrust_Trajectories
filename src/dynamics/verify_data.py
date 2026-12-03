"""Replay archived solutions and plot the selected transfers with their halo orbits."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import numpy as np
import matplotlib.pyplot as plt
from src.machine_learning.archive import records, phase_files
from src.dynamics.cr3bp import DB, ARCHIVE, OUT, FAMILIES, positive, path, orbit_row, orbit, LU, TU
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=ARCHIVE)
    p.add_argument("--database", type=Path, default=DB)
    p.add_argument("--initial-family", choices=FAMILIES, default="EML1S")
    p.add_argument("--final-family", choices=FAMILIES, default="EML2S")
    p.add_argument("--family-size", type=positive, default=50)
    p.add_argument("--initial-orbit", type=positive, default=12)
    p.add_argument("--limit", type=positive)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    prefix = f"{a.family_size}_{a.initial_family}_{a.initial_orbit}_{a.final_family}_"
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    halos = set()
    rows = []
    for file in phase_files(a.directory, prefix):
        for i, r in enumerate(records(file), 1):
            result = dict(
                source_file=file.name,
                transfer_index=i,
                transfer_name=r.get("name", str(i)),
                propagated=False,
            )
            try:
                if not r.get("converged", True):
                    raise ValueError("Marked unconverged")
                x = np.asarray(r["X0"]).reshape(6)
                goal = np.asarray(r["Xf"]).reshape(6)
                q = np.asarray(r["solution"]).reshape(8)
                y = path(x, q, r["c_n"], r["T_n"])
                error = y[-1, :6] - goal
                result.update(
                    propagated=True,
                    position_miss_km=np.linalg.norm(error[:3]) * LU,
                    velocity_miss_km_s=np.linalg.norm(error[3:]) * LU / TU,
                )
                ax.plot(*y[:, :3].T, color="firebrick", lw=0.6)
                halos.update(
                    [
                        (a.initial_family, int(r["initial_orbit_number"])),
                        (a.final_family, int(r["final_orbit_number"])),
                    ]
                )
            except (ValueError, KeyError, ArithmeticError) as exc:
                result["error"] = str(exc)
            rows.append(result)
            if len(rows) == a.limit:
                break
        if len(rows) == a.limit:
            break
    for family, num in sorted(halos):
        y = orbit(orbit_row(family, num, a.database, a.family_size))
        ax.plot(*y[:, :3].T, color="m" if family == a.initial_family else "k", lw=1)
    ax.set(
        xlabel="x [LU]",
        ylabel="y [LU]",
        zlabel="z [LU]",
        title=f"{sum(r['propagated'] for r in rows)} of {len(rows)} records propagated",
    )
    ax.set_aspect("equal")
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "verified_transfers.png")
    pd.DataFrame(rows).to_csv(a.out / "verified_transfers.csv", index=False)


if __name__ == "__main__":
    main()
