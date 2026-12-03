"""Generate and shoot one diffusion guess at a time for each saved phase-grid row."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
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
sys.path.insert(0,str(ROOT))
from src.machine_learning.diffusion import FEATURES, draw
from src.model_validation.compare_orbit_pair import MODELS, measure


def load_worker(checkpoint):
    global model, thread_limit
    thread_limit = threadpool_limits(1)
    model = joblib.load(checkpoint)


class PhaseNoise:
    """Select this phase's initial noise from the matched grid's seeded draw stream."""
    def __init__(self, seed, size, position):
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.position = position

    def normal(self, *, size):
        noise = self.rng.normal(size=(self.size, size[1]))
        return noise[self.position:self.position+1]


def solve_pair(task, seed, count, maximum, timeout):
    position, row = task
    stream = PhaseNoise(seed, count, position)
    features = model["xs"].transform(pd.DataFrame([row])[FEATURES])
    attempts = []
    for sample in range(maximum):
        guess = draw(model, features, stream)[0]
        result = measure(row, guess, sample, "Diffusion", timeout)
        result["draw_number"] = sample + 1
        attempts.append(result)
        if result["verified"]:
            break
    return attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Orbit-pair run folders containing phase_grid.csv")
    parser.add_argument("--max-draws",type=int,default=16)
    parser.add_argument("--out",type=Path,default=ROOT/"results/model_validation/first_verified_diffusion")
    args = parser.parse_args()
    if args.max_draws < 1:
        parser.error("--max-draws must be positive")
    out = args.out/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    checkpoint=MODELS/"diffusion_original/conditional_diffusion.joblib"
    digest=sha256(checkpoint.read_bytes()).hexdigest()
    summaries=[]
    for run in args.runs:
        settings=json.loads((run/"settings.json").read_text())
        if digest != settings["checkpoint_sha256"]["Diffusion"]:
            raise ValueError("Model differs from the matched validation run")
        rows=pd.read_csv(run/"phase_grid.csv",float_precision="round_trip").to_dict("records")
        solve=partial(solve_pair,seed=settings["seed"],count=len(rows),maximum=args.max_draws,
                      timeout=settings["timeout_seconds"])
        start=perf_counter()
        with ProcessPoolExecutor(settings["workers"],initializer=load_worker,initargs=(checkpoint,)) as pool:
            cases=list(pool.map(solve, enumerate(rows)))
        elapsed=perf_counter()-start
        folder=out/run.name
        folder.mkdir()
        attempts=pd.DataFrame([r for case in cases for r in case])
        solutions=attempts.loc[attempts.verified]
        assert solutions.candidate_row_index.is_unique
        assert all((case[-1]["verified"] or len(case)==args.max_draws) and
                   not any(r["verified"] for r in case[:-1]) for case in cases)
        attempts.to_csv(folder/"attempts.csv",index=False)
        solutions.to_csv(folder/"verified_solutions.csv",index=False)
        summaries.append(dict(source_run=run.name,initial_orbit=settings["initial_orbit"],
                              final_orbit=settings["final_orbit"],pairs=len(rows),verified=len(solutions),
                              attempts=len(attempts),max_draws=args.max_draws,seed=settings["seed"],
                              workers=settings["workers"],wall_seconds=elapsed))
        pd.DataFrame(summaries).to_csv(out/"summary.csv",index=False)
        print(f"{run.name}: {len(solutions)}/{len(rows)} verified in {len(attempts)} attempts",flush=True)


if __name__=="__main__":
    main()
