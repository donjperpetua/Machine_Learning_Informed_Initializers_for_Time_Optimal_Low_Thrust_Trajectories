"""Single-shooting boundary conditions and transfer correction."""
import numpy as np
from scipy.optimize import root
from src.dynamics.cr3bp import terminal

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
            # A trial guess can fail to propagate. Give the root solver a finite penalty so it can
            # try another step.
            if not np.isfinite(q).all():
                return np.full(8, 1e100)
            with np.errstate(over="ignore"):
                distance = np.hypot.reduce(q - seed)
            return np.full(8, 100 + min(distance, 1e100))

    opts = {"xtol": 1e-10, ("maxfev" if method == "hybr" else "maxiter"): maxeval}
    if method == "lm":
        opts.update(ftol=1e-14, xtol=1e-14)
    result = root(fun, seed, method=method, options=opts)
    # With unit initial mass and constant mass flow thrust/c, c/thrust is the time to zero mass.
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


