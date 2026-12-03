"""Generate a phase-grid transfer archive by single shooting and linear continuation."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from src.transfers.shooting import shoot
from src.dynamics.cr3bp import (
    positive,
    terminal,
    path,
    LU,
    TU,
    MU,
    save_mat,
    struct_array,
    orbit_row,
    orbit,
)
from src.dynamics.generate_50phase_feature_dataset import orbit_options, features


def predict_delta(x, q, delta, c, thrust):
    h = 1e-6
    J = np.column_stack(
        [
            (terminal(x, q + step, c, thrust) - terminal(x, q - step, c, thrust))
            / (2 * h)
            for step in h * np.eye(8)
        ]
    )
    return np.linalg.lstsq(J, np.r_[delta, 0.0, 0.0], rcond=None)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    orbit_options(p)
    p.set_defaults(initial_phase=331.0, phases=25)
    p.add_argument(
        "--orbits", type=positive, help="Number of arrival orbits starting at 1"
    )
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--initial-guess", type=float, nargs=8, help="Seven costates and time of flight"
    )
    p.add_argument("--max-evaluations", type=positive, default=10000)
    a = p.parse_args()
    n = a.orbits or a.family_size
    tables = [features(a, i + 1) for i in range(n)]
    m, f, x, _ = tables[0]
    phase = int(m.initial_phase_deg[0])
    c = f.c_n[0]
    thrust = f.T_n[0]
    targets = np.stack([t[3] for t in tables], axis=1)
    seed = (
        a.initial_guess
        if a.initial_guess
        else np.r_[np.random.default_rng(a.seed).uniform(-1, 1, 7), 1.0]
    )
    first = shoot(x, targets[0, 0], seed, c, thrust, "lm", a.max_evaluations)
    if not first.accepted:
        raise RuntimeError(
            f"Initial shooting failed (residual {np.linalg.norm(first.fun):g}). Try another --seed or --initial-guess."
        )
    q = first.x
    lt = np.tile(q[:, None, None], (1, a.phases, n))
    cvg = np.zeros((a.phases, n), bool)
    for j in range(a.phases):
        for i in range(n):
            try:
                if i:
                    q = q + predict_delta(
                        x, q, targets[j, i] - targets[j, i - 1], c, thrust
                    )
                elif j:
                    q = lt[:, j - 1, i].copy()
                    q = q + predict_delta(
                        x, q, targets[j, i] - targets[j - 1, i], c, thrust
                    )
                r = shoot(x, targets[j, i], q, c, thrust, "lm", a.max_evaluations)
                if r.accepted:
                    q = r.x
                    lt[:, j, i] = q
                    cvg[j, i] = True
            except (ValueError, np.linalg.LinAlgError) as exc:
                warnings.warn(f"Orbit {i + 1} phase {j + 1}: {exc}")
    records = []
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    for family, number in [(a.initial_family, a.initial_orbit)] + [
        (a.final_family, i + 1) for i in range(n)
    ]:
        halo = orbit(orbit_row(family, number, a.database, a.family_size))
        ax.plot(*halo[:, :3].T, color="0.5", lw=0.7)
    times = lt[-1][cvg]
    scale = (
        ScalarMappable(norm=Normalize(times.min(), times.max()), cmap="jet")
        if times.size
        else None
    )
    for i in range(n):
        _, f, _, _ = tables[i]
        for j in np.flatnonzero(cvg[:, i]):
            q = lt[:, j, i]
            r = dict(
                name=f"I{a.initial_orbit:03d}_IP{phase:03d}_F{i + 1:03d}_FP{j + 1:03d}",
                T_n=thrust,
                c_n=c,
                initial_orbit_number=a.initial_orbit,
                initial_jacobi=f.initial_jacobi[0],
                initial_Az=f.initial_Az[0],
                initial_phase=phase,
                final_orbit_number=i + 1,
                final_jacobi=f.final_jacobi[0],
                final_Az=f.final_Az[0],
                final_phase=j * 360 / a.phases,
                X0=x,
                Xf=targets[j, i],
                costates=q[:7],
                time_of_flight=q[-1],
                solution=q,
                converged=True,
            )
            records.append(r)
            xyz = path(x, q, c, thrust)[:, :3]
            ax.plot(*xyz.T, color=scale.to_rgba(q[-1]))
    k = int(cvg.size - cvg.sum())
    metadata = dict(
        initial_family=a.initial_family,
        final_family=a.final_family,
        num_initial_orbits=a.family_size,
        num_final_orbits=a.family_size,
        initial_orbit_number=a.initial_orbit,
        initial_phase=phase,
        num_phases_initial=1,
        num_phases_final=a.phases,
        Isp=a.isp,
        c_n=c,
        T_n=thrust,
        LU=LU,
        TU=TU,
        mu=MU,
        initial_jacobi=f.initial_jacobi[0],
        initial_Az=f.initial_Az[0],
        num_successful=len(records),
        num_failed=k,
    )
    base = f"{a.family_size}_{a.initial_family}_{a.initial_orbit}"
    dest = (
        a.out
        / f"{a.isp:g}_Isp_{round(a.acceleration * 1e9)}_um_s2"
        / base
        / f"{base}_{a.final_family}_{phase}.mat"
    )
    save_mat(
        dest,
        metadata=metadata,
        dataset=struct_array(records),
        lt=lt,
        cvg=cvg[None, :, :],
        k=k,
    )
    if scale:
        fig.colorbar(scale, ax=ax, label="Time of flight [TU]")
    ax.set(
        xlabel="x [LU]",
        ylabel="y [LU]",
        zlabel="z [LU]",
        title=f"{len(records)} converged transfers",
    )
    fig.savefig(dest.with_suffix(".png"))
    print(dest)


if __name__ == "__main__":
    main()
