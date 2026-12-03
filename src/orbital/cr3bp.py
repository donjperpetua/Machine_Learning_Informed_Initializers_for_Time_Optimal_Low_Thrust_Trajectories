"""Shared Earth-Moon rotating-frame dynamics, units and shooting conditions."""

from contextvars import ContextVar
from time import monotonic
from pathlib import Path

shooting_deadline = ContextVar('shooting_deadline', default=None)
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.io import savemat

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT.parents[1]
DB = PIPELINE / "data/orbits/catalogs"
FULL_DB = PIPELINE / "data/orbits/full_families"
ARCHIVE = PIPELINE / "data/transfers/phase_archives"
OUT = PIPELINE / "results/orbital"
MU, LU, TU = 1.215058560962404e-2, 389703.0, 382981.0
C = 4170 * 9.80665e-3 / (LU / TU)
THRUST = (5e-3 / 3000) * TU / (LU / TU)
AXES = ["x", "y", "z", "vx", "vy", "vz"]
FAMILIES = {
    f"EML{i}{h}": f"Halo_{label}_L{i}"
    for i in (1, 2)
    for h, label in (("N", "Northern"), ("S", "Southern"))
}
X0 = [f"X0_{i}" for i in range(1, 7)]
XF = [f"Xf_{i}" for i in range(1, 7)]
TARGETS = [f"costate_{i}" for i in range(1, 8)] + ["time_of_flight"]


def positive(s):
    v = int(s)
    if v <= 0:
        raise ValueError("Expected a positive integer")
    return v


def catalogue(family, directory=DB, size=50):
    suffix = f"_{size}" if size else ""
    f = directory / f"Earth_Moon_{FAMILIES[family]}{suffix}.xlsx"
    rows = (
        pd.read_excel(f, header=None).iloc[:, :8].apply(pd.to_numeric, errors="coerce")
    )
    return rows.dropna(how="all").to_numpy(dtype=float)


def orbit_row(family, number, directory=DB, size=50):
    rows = catalogue(family, directory, size)
    if not 1 <= number <= len(rows):
        raise ValueError(f"Orbit number outside 1..{len(rows)}")
    return rows[number - 1]


def derivatives(t, s, c=None, thrust=None):
    deadline = shooting_deadline.get()
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError('Per-transfer shooting time limit reached')
    x, y, z, vx, vy, vz = s[:6]
    a, b = x + MU, x + MU - 1
    yz = y * y + z * z
    p, q = a * a + yz, b * b + yz
    A, B = (1 - MU) / p**1.5, MU / q**1.5
    K = A + B
    ax, ay, az = 2 * vy + x - a * A - b * B, (1 - K) * y - 2 * vx, -K * z
    if c is None:
        return [vx, vy, vz, ax, ay, az]
    m, lx, ly, lz, i, j, k, _ = s[6:]
    norm = (i * i + j * j + k * k) ** 0.5
    if m <= 0 or norm == 0:
        raise ValueError("Invalid mass or velocity costate")
    u = -thrust / (m * norm)
    A, B = A / p, B / q
    H, D, E = A + B, a * A + b * B, a * a * A + b * b * B
    return [
        vx,
        vy,
        vz,
        ax + u * i,
        ay + u * j,
        az + u * k,
        -thrust / c,
        i * (K - 3 * E - 1) - 3 * D * (y * j + z * k),
        -3 * y * i * D + j * (K - 3 * y * y * H - 1) - 3 * y * z * k * H,
        -3 * z * i * D - 3 * y * z * j * H + k * (K - 3 * z * z * H),
        2 * j - lx,
        -2 * i - ly,
        -lz,
        -thrust * norm / m**2,
    ]


def integrate(initial, tf, times=None, engine=(), tol=1e-12):
    if not np.isfinite(initial).all() or not np.isfinite(tf) or tf <= 0:
        raise ValueError("Nonfinite initial state or invalid flight time")
    if engine and (min(engine) <= 0 or initial[6] <= tf * engine[1] / engine[0]):
        raise ValueError("Engine or terminal mass invalid")
    # DOP853 evaluates intermediate trial states before it can assess step error.
    # Return a failed evaluation to the shooting solver when arithmetic breaks down.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            r = solve_ivp(
                derivatives,
                (0, tf),
                initial,
                args=engine,
                method="DOP853",
                t_eval=times,
                rtol=tol,
                atol=tol,
            )
    except FloatingPointError as exc:
        raise ValueError(f"Nonfinite arithmetic during trajectory integration: {exc}") from exc
    if not r.success:
        raise ValueError(r.message)
    if not np.isfinite(r.y).all():
        raise ValueError("Trajectory integration produced a nonfinite state")
    return r.y.T


def orbit(row, n=501):
    return integrate(row[:6], row[6], np.linspace(0, row[6], n))


def boundary(row, phase):
    return integrate(row[:6], row[6] * phase / 360)[-1] if phase else row[:6].copy()


def path(x, q, c, thrust, n=500, tol=1e-12):
    return integrate(
        np.r_[x, 1.0, q[:7]], q[-1], np.linspace(0, q[-1], n), (c, thrust), tol
    )


def terminal(x, q, c, thrust):
    y = integrate(np.r_[x, 1.0, q[:7]], q[-1], [q[-1]], (c, thrust), 1e-10)[-1]
    return np.r_[y[:6], np.linalg.norm(y[7:13]) - 1, y[13]]


def residual(x, goal, q, c, thrust):
    end = terminal(x, q, c, thrust)
    end[:6] = goal - end[:6]
    return end


def shoot(x, goal, seed, c, thrust, method="hybr", maxeval=10000):
    calls = []

    def fun(q):
        calls.append(q.copy())
        try:
            return residual(x, goal, q, c, thrust)
        except (ValueError, FloatingPointError):
            if not np.isfinite(q).all():
                return np.full(8, 1e100)
            with np.errstate(over="ignore"):
                distance = np.hypot.reduce(q - seed)
            return np.full(8, 100 + min(distance, 1e100))

    opts = {"xtol": 1e-10, ("maxfev" if method == "hybr" else "maxiter"): maxeval}
    if method == "lm":
        opts.update(ftol=1e-14, xtol=1e-14)
    result = root(fun, seed, method=method, options=opts)
    result.accepted = bool(
        result.success
        and np.linalg.norm(result.fun) < 1e-6
        and 0 < result.x[-1] < c / thrust
    )
    # Count hybrid trial steps by excluding initialization and finite-difference probes.
    result.trials = np.nan
    if method == "hybr":
        trace = np.asarray(calls)
        j = 3
        trials = 0
        while j < len(trace):
            if j + 8 <= len(trace):
                base = trace[j].copy()
                base[0] = trace[j + 1, 0]
                steps = np.sqrt(np.finfo(float).eps) * np.where(
                    base != 0, abs(base), 1.0
                )
                if np.array_equal(trace[j : j + 8], base + np.diag(steps)):
                    j += 8
                    continue
            j += 1
            trials += 1
        result.trials = trials
    return result


def struct_array(records):
    if not records:
        return np.empty((1, 0))
    arr = np.empty((1, len(records)), dtype=[(key, object) for key in records[0]])
    for i, r in enumerate(records):
        for key, value in r.items():
            arr[key][0, i] = value
    return arr


def save_mat(dest, **items):
    dest.parent.mkdir(parents=True, exist_ok=True)
    savemat(dest, items, do_compression=True, oned_as="column", long_field_names=True)
