"""Run MLP-started continuation on one or more saved orbit-pair grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.model_validation.compare_orbit_pair import MODELS, REFINED, measure, warm_worker, runtime_info


def solve_chain(task):
    rows, guesses, timeout = task
    previous = None
    source_index = None
    results = []
    for row, guess in zip(rows, guesses):
        warm = previous is not None
        result = measure(row, previous if warm else guess, 0, "MLP-started continuation", timeout)
        result["seed_source"] = "continuation" if warm else "MLP"
        result["source_candidate_index"] = source_index
        if result["verified"]:
            previous = np.array([result[name] for name in REFINED])
            source_index = row["candidate_row_index"]
        results.append(result)
    return results


def evaluate(run, out, checkpoint):
    settings = json.loads((run / "settings.json").read_text())
    if sha256(checkpoint.read_bytes()).hexdigest() != settings["checkpoint_sha256"]["MLP"]:
        raise ValueError(f"MLP checkpoint differs from the matched benchmark in {run}")
    grid = pd.read_csv(run / "phase_grid.csv", float_precision="round_trip")
    if grid.duplicated(["initial_phase", "final_phase"]).any():
        raise ValueError("Duplicate phase pair in source grid")
    grid = grid.sort_values(["initial_phase", "final_phase"]).reset_index(drop=True)
    with ProcessPoolExecutor(settings["workers"], initializer=warm_worker, initargs=(0,)) as pool, threadpool_limits(1):
        list(pool.map(warm_worker, range(settings["workers"])))
        start = perf_counter()
        model = joblib.load(checkpoint)
        x = model["X_scaler"].transform(grid[model["feature_columns"]])
        guesses = model["y_scaler"].inverse_transform(model["model"].predict(x))
        tasks = [(group.to_dict("records"), guesses[group.index], settings["timeout_seconds"])
                 for _, group in grid.groupby("initial_phase", sort=False)]
        results = [row for batch in pool.map(solve_chain, tasks) for row in batch]
        elapsed = perf_counter() - start
    attempts = pd.DataFrame(results)
    verified = attempts.loc[attempts.verified]
    assert len(attempts) == len(grid) and attempts.candidate_row_index.is_unique
    assert verified.replay_residual_norm.lt(1e-6).all() and verified.optimizer_residual_norm.lt(1e-6).all()
    initial, final = settings["initial_orbit"], settings["final_orbit"]
    attempts.to_csv(out / f"{initial}-{final}_attempts.csv", index=False)
    cold = attempts.seed_source.eq("MLP")
    return dict(initial_orbit=initial, final_orbit=final, verified=len(verified), pairs=len(grid),
                coverage=len(verified)/len(grid), wall_seconds=elapsed, cold_attempts=int(cold.sum()),
                cold_verified=int(attempts.loc[cold,"verified"].sum()), warm_attempts=int((~cold).sum()),
                warm_verified=int(attempts.loc[~cold,"verified"].sum()), source_run=run.name,
                workers=settings["workers"], timeout_seconds=settings["timeout_seconds"],
                mlp_sha256=settings["checkpoint_sha256"]["MLP"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Orbit-pair run directories containing phase_grid.csv")
    parser.add_argument("--out", type=Path, default=ROOT/"results/model_validation/mlp_continuation")
    args = parser.parse_args()
    out = args.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    (out/"runtime.json").write_text(json.dumps(runtime_info(), indent=2))
    rows = []
    for run in args.runs:
        row = evaluate(run, out, MODELS/"mlp_costates_tof_16features_states.joblib")
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/"summary.csv", index=False)
        print(f"{run.name}: {row['verified']}/{row['pairs']} in {row['wall_seconds']:.1f} s",flush=True)
    print(out)
