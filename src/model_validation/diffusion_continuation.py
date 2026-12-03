"""Cold-start continuation with diffusion; optionally reseed failed warm attempts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.model_validation.compare_orbit_pair import MODELS, REFINED, measure, runtime_info
from src.model_validation.first_verified_diffusion import load_worker, solve_pair


def chain(rows, seed, count, maximum, timeout, rescue):
    previous = parent = None
    attempts = []
    for row in rows:
        warm = previous is not None
        if warm:
            result = measure(row, previous, 0, "Continuation", timeout)
            result.update(seed_source="warm", source_candidate_index=parent)
            attempts.append(result)
        if not warm or (rescue and not result["verified"]):
            draws = solve_pair((row["grid_position"], row), seed, count, maximum, timeout)
            for result in draws:
                result.update(seed_source="rescue" if warm else "cold", source_candidate_index=None)
            attempts.extend(draws)
            result = draws[-1]
        # Across a failed phase, retain the last verified solution as the seed for the next phase.
        if result["verified"]:
            previous = np.array([result[name] for name in REFINED])
            parent = row["candidate_row_index"]
    return attempts


def evaluate(run, out, checkpoint, digest, rescue, maximum):
    cfg = json.loads((run / "settings.json").read_text())
    if cfg["checkpoint_sha256"]["Diffusion"] != digest:
        raise ValueError("Saved grid uses a different diffusion checkpoint")
    grid = pd.read_csv(run/"phase_grid.csv", float_precision="round_trip")
    grid["grid_position"] = np.arange(len(grid))
    if grid.duplicated(["initial_phase","final_phase"]).any() or not grid.candidate_row_index.is_unique:
        raise ValueError("Duplicate phase-pair identifiers")
    tasks = [group.sort_values("final_phase").to_dict("records")
             for _, group in grid.groupby("initial_phase", sort=True)]
    solve = partial(chain, seed=cfg["seed"], count=len(grid), maximum=maximum,
                    timeout=cfg["timeout_seconds"], rescue=rescue)
    start = perf_counter()
    with ProcessPoolExecutor(cfg["workers"], initializer=load_worker, initargs=(checkpoint,)) as pool:
        rows = [row for batch in pool.map(solve, tasks) for row in batch]
    elapsed = perf_counter()-start
    table = pd.DataFrame(rows)
    winners = table.loc[table.verified]
    assert winners.candidate_row_index.is_unique and table.candidate_row_index.nunique()==len(grid)
    assert winners.replay_residual_norm.lt(1e-6).all() and winners.optimizer_residual_norm.lt(1e-6).all()
    assert all(not group.verified.iloc[:-1].any() for _,group in table.groupby("candidate_row_index"))
    folder = out/run.name
    folder.mkdir()
    table.to_csv(folder/"attempts.csv", index=False)
    winners.to_csv(folder/"verified_solutions.csv", index=False)
    return dict(initial_orbit=cfg["initial_orbit"], final_orbit=cfg["final_orbit"], pairs=len(grid),
                verified=len(winners), attempts=len(table), wall_seconds=elapsed, rescue=rescue,
                max_draws=maximum, seed=cfg["seed"], workers=cfg["workers"],timeout_seconds=cfg["timeout_seconds"],
                checkpoint_sha256=digest, **{kind+"_attempts":int(table.seed_source.eq(kind).sum())
                for kind in ["cold","warm","rescue"]}, **{kind+"_verified":int(winners.seed_source.eq(kind).sum())
                for kind in ["cold","warm","rescue"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+",type=Path,help="Run folders containing phase_grid.csv")
    parser.add_argument("--rescue",action="store_true",help="Retry a failed continuation step with diffusion")
    parser.add_argument("--max-draws",type=int,default=16)
    parser.add_argument("--out",type=Path,default=ROOT/"results/model_validation/diffusion_continuation")
    args=parser.parse_args()
    if args.max_draws<1:
        parser.error("--max-draws must be positive")
    out=args.out/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    (out/"runtime.json").write_text(json.dumps(runtime_info(),indent=2))
    checkpoint=MODELS/"diffusion_original/conditional_diffusion.joblib"
    digest=sha256(checkpoint.read_bytes()).hexdigest()
    results=[]
    for run in args.runs:
        row=evaluate(run,out,checkpoint,digest,args.rescue,args.max_draws)
        results.append(row)
        pd.DataFrame(results).to_csv(out/"summary.csv",index=False)
        print(f"{run.name}: {row['verified']}/{row['pairs']} in {row['wall_seconds']:.1f} s",flush=True)
    print(out)
