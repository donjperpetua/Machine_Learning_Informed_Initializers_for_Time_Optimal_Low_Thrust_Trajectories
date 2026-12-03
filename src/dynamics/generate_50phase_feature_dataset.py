"""Generate candidate features for equally spaced arrival phases of a halo pair."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import numpy as np
import pandas as pd
from src.dynamics.cr3bp import (
    AXES,
    C,
    THRUST,
    MU,
    LU,
    TU,
    OUT,
    DB,
    FAMILIES,
    positive,
    orbit_row,
    orbit,
    boundary,
    integrate,
    save_mat,
)


def orbit_options(p):
    p.add_argument("--database", type=Path, default=DB)
    p.add_argument("--family-size", type=positive, default=50)
    p.add_argument("--initial-family", choices=FAMILIES, default="EML1S")
    p.add_argument("--final-family", choices=FAMILIES, default="EML2S")
    p.add_argument("--initial-orbit", type=positive, default=12)
    p.add_argument("--initial-phase", type=float, default=0.0)
    p.add_argument("--phases", type=positive, default=50)
    p.add_argument("--isp", type=float, default=4170.0)
    p.add_argument(
        "--acceleration",
        type=float,
        default=5e-3 / 3000,
        help="Initial thrust acceleration in km/s^2",
    )
    p.add_argument("--out", type=Path, default=OUT)


def features(a, final_number):
    phase = int(np.sign(a.initial_phase) * np.floor(abs(a.initial_phase) + 0.5)) % 360
    dep = orbit_row(a.initial_family, a.initial_orbit, a.database, a.family_size)
    arr = orbit_row(a.final_family, final_number, a.database, a.family_size)
    x = boundary(dep, phase)
    angles = np.arange(a.phases) * 360 / a.phases
    states = integrate(arr[:6], arr[6], arr[6] * angles / 360)
    meta = pd.DataFrame(
        dict(
            initial_family=a.initial_family,
            initial_orbit_number=a.initial_orbit,
            initial_phase_deg=phase,
            final_family=a.final_family,
            final_orbit_number=final_number,
            final_phase_deg=angles,
            phase_sample_index=np.arange(1, a.phases + 1),
        )
    )
    f = pd.DataFrame(
        dict(
            initial_phase_sin=np.sin(np.deg2rad(phase)),
            initial_phase_cos=np.cos(np.deg2rad(phase)),
            final_phase_sin=np.sin(np.deg2rad(angles)),
            final_phase_cos=np.cos(np.deg2rad(angles)),
            initial_jacobi=dep[7],
            initial_Az=max(abs(orbit(dep)[:, 2])),
            final_jacobi=arr[7],
            final_Az=max(abs(orbit(arr)[:, 2])),
        )
    )
    for j, k in enumerate(AXES):
        f["X0_" + k] = x[j]
    for j, k in enumerate(AXES):
        f["Xf_" + k] = states[:, j]
    f["c_n"] = C * a.isp / 4170
    f["T_n"] = THRUST * a.acceleration / (5e-3 / 3000)
    return meta, f, x, states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    orbit_options(p)
    p.add_argument("--final-orbit", type=positive, default=1)
    a = p.parse_args()
    m, f, x, xf = features(a, a.final_orbit)
    dataset = pd.concat([m, f], axis=1)
    base = (
        a.out
        / f"features_{a.phases}phase_{a.initial_family}_{a.initial_orbit}_{a.final_family}_{a.final_orbit}_IP{m.initial_phase_deg[0]:03d}"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(base.with_suffix(".csv"), index=False)

    def columns(table):
        return {k: table[k].to_numpy() for k in table}

    save_mat(
        base.with_suffix(".mat"),
        dataset=columns(dataset),
        features=columns(f),
        metadata=columns(m),
        X0=x,
        Xf_samples=xf.T,
        final_phase_deg=m.final_phase_deg.to_numpy(),
        C0=f.initial_jacobi[0],
        Cf=f.final_jacobi[0],
        Az0=f.initial_Az[0],
        Azf=f.final_Az[0],
        c_n=f.c_n[0],
        T_n=f.T_n[0],
        mu=MU,
        LU=LU,
        TU=TU,
    )
    print(base.with_suffix(".csv"))


if __name__ == "__main__":
    main()
