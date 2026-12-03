"""Plot the two southern halo orbit families in 3D and the XZ and XY planes."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from src.dynamics.cr3bp import OUT, FULL_DB, positive, catalogue, orbit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database", type=Path, default=FULL_DB)
    p.add_argument("--limit", type=positive, help="Maximum orbits per family")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    rows = np.vstack(
        [catalogue(k, a.database, None)[: a.limit] for k in ("EML1S", "EML2S")]
    )
    mapping = ScalarMappable(
        norm=Normalize(min(rows[:, 7]), max(rows[:, 7])), cmap="turbo"
    )
    fig = plt.figure(layout="constrained")
    ax = fig.add_subplot(projection="3d")
    planes, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for row in rows:
        xyz = orbit(row)[:, :3]
        color = mapping.to_rgba(row[7])
        ax.plot(*xyz.T, color=color, lw=0.8)
        for panel, j in zip(axes, (2, 1)):
            panel.plot(xyz[:, 0], xyz[:, j], color=color, lw=0.8)
    ax.set(xlabel="x [LU]", ylabel="y [LU]", zlabel="z [LU]")
    ax.set_aspect("equal")
    for panel, y in zip(axes, ("z", "y")):
        panel.set(xlabel="x [LU]", ylabel=f"{y} [LU]", aspect="equal")
    fig.colorbar(mapping, ax=ax, label="Jacobi constant")
    planes.colorbar(mapping, ax=axes, label="Jacobi constant")
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "halo_families_3d.png")
    planes.savefig(a.out / "halo_projections.png")


if __name__ == "__main__":
    main()
