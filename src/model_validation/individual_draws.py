"""Compare individual conditional diffusion guesses on a reproducible validation subset."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from src.machine_learning.diffusion import FEATURES, TARGETS, draw
from src.model_validation.ml_output_validation import validate_case


def solve(record):
    start = perf_counter()
    row = pd.Series(record)
    result = validate_case(row, int(row.candidate_row_index), 10000, timeout_seconds=record['timeout_seconds'])
    for key in ["replay_residual_norm", *[f"refined_costate_{j}" for j in range(1,8)]]:
        result.setdefault(key, np.nan)
    result.update(model="diffusion_original", seed=record["seed"],
                  solve_seconds=perf_counter()-start)
    for name in TARGETS:
        result["predicted_"+name] = record["predicted_"+name]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=32, help="Validation transfers sampled without replacement")
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[73, 74, 75])
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=Path, help="Resume an existing validation run directory")
    parser.add_argument("--timeout-seconds", type=float, default=120, help="Maximum integration and shooting time per remaining transfer")
    args = parser.parse_args()
    if not np.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("Specify a positive finite timeout")
    if args.resume:
        run = args.resume.resolve()
        saved = json.loads((run / "settings.json").read_text())
        for key in ("cases", "selection_seed", "seeds", "budgets"):
            setattr(args, key, saved[key])
    budgets = sorted(set(args.budgets))
    if min(budgets)<1 or args.workers<1 or len(set(args.seeds))!=len(args.seeds) or min(args.seeds+[args.selection_seed])<0:
        parser.error("Use positive budgets/workers and distinct nonnegative sampling seeds")
    raw = pd.read_csv(ROOT/"data/raw/all_transfers_combined.csv")
    frame = raw.loc[raw.converged.eq(1) & np.isfinite(raw[FEATURES+TARGETS]).all(axis=1)].reset_index(drop=True)
    split = pd.read_csv(ROOT/"data/processed/split_indices_16features_states.csv")
    if not np.array_equal(np.sort(split.dataset_row_index),np.arange(len(frame))):
        raise ValueError("Saved split does not partition the filtered rows")
    valid = split.loc[split.split.eq("validation"),"dataset_row_index"].to_numpy()
    if not 1 <= args.cases <= len(valid):
        parser.error(f"--cases must be between 1 and {len(valid)}")
    ids = np.sort(np.random.default_rng(args.selection_seed).choice(valid,args.cases,replace=False))
    selected = frame.iloc[ids].copy()
    selected["candidate_row_index"] = ids
    checkpoint = ROOT/"models/diffusion_original/conditional_diffusion.joblib"
    model = joblib.load(checkpoint)
    if model["features"]!=FEATURES or model["targets"]!=TARGETS:
        raise ValueError("Unexpected checkpoint schema")
    completed = set()
    attempt_columns = None
    keys = ["seed", "sample_id", "candidate_row_index"]
    if args.resume:
        if sha256(checkpoint.read_bytes()).hexdigest() != saved["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from the original run")
        cases = pd.read_csv(run / "validation_cases.csv")
        if not np.array_equal(ids, cases.candidate_row_index) or not np.array_equal(selected.transfer_name, cases.transfer_name):
            raise ValueError("Saved validation cases differ")
        if (run / "attempts.csv").exists():
            history = pd.read_csv(run / "attempts.csv")
            completed = set(history[keys].itertuples(index=False, name=None))
            if (len(completed) != len(history) or not history.seed.isin(args.seeds).all()
                    or not history.sample_id.isin(range(max(budgets))).all()
                    or not history.candidate_row_index.isin(ids).all()
                    or history.verified.isna().any()):
                raise ValueError("Invalid existing attempt records")
            attempt_columns = history.columns.tolist()
        print(f"Resuming with {len(completed)} attempts already saved", flush=True)
        (run / "resume_settings.json").write_text(json.dumps(dict(timeout_seconds=args.timeout_seconds, workers=args.workers, previously_saved=len(completed)), indent=2))
    else:
        run = ROOT/"results/model_validation/individual_draws"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run.mkdir(parents=True)
        print(f"Writing {len(ids)*len(args.seeds)*max(budgets)} shooting attempts to {run}",flush=True)
        selected[["candidate_row_index","transfer_name","initial_phase","final_phase","final_orbit_number"]].to_csv(run/"validation_cases.csv",index=False)
        (run/"settings.json").write_text(json.dumps(dict(**{k:v for k,v in vars(args).items() if k != "resume"},checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),partition="validation",shooting_tolerance=1e-6,max_evaluations=10000),indent=2))
    scaled = model["xs"].transform(selected[FEATURES])
    # Submit one draw batch at a time and persist it before starting the next.
    # A full-partition run therefore keeps only one batch of case dictionaries in memory.
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            for sample in range(max(budgets)):
                batch = selected.copy()
                batch["sample_id"] = sample
                batch["seed"] = seed
                # On resume, generate the full batch before skipping completed rows to preserve the
                # seeded draw sequence.
                batch[["predicted_" + name for name in TARGETS]] = draw(model, scaled, rng)
                batch["timeout_seconds"] = args.timeout_seconds
                pending = [row for row in batch.to_dict("records")
                           if (seed, sample, row["candidate_row_index"]) not in completed]
                if not pending:
                    continue
                futures = [pool.submit(solve, row) for row in pending]
                print(f"Seed {seed}, draw {sample+1}: checking {len(pending)} transfers", flush=True)
                with (run / "attempts.csv").open("a", newline="") as stream:
                    writer = None
                    for count, future in enumerate(as_completed(futures), 1):
                        result = future.result()
                        if writer is None:
                            new_file = attempt_columns is None
                            if new_file:
                                attempt_columns = list(result)
                            writer = csv.DictWriter(stream, fieldnames=attempt_columns)
                            if new_file:
                                writer.writeheader()
                        writer.writerow(result)
                        stream.flush()
                        if count % 32 == 0 or count == len(pending):
                            print(f"Seed {seed}, draw {sample+1}: saved {count}/{len(pending)} outstanding attempts", flush=True)
    results = pd.read_csv(run / "attempts.csv")
    results.loc[results.verified].to_csv(run/"verified_solutions.csv",index=False)
    summary=[]
    per_seed=[]
    for k in budgets:
        subset=results.loc[results.sample_id<k]
        # Each transfer counts once per seed if any draw within the budget verifies.
        first=subset.groupby(["seed","candidate_row_index"]).verified.any()
        for seed,rates in first.groupby(level="seed"):
            per_seed.append(dict(draw_budget=k,seed=seed,covered=rates.sum(),cases=len(rates),coverage=rates.mean()))
        verified=subset.loc[subset.verified]
        summary.append(dict(draw_budget=k,covered=first.sum(),case_seed_pairs=len(first),
                            coverage=first.mean(),verified_attempts=len(verified),attempts=len(subset),
                            per_draw_rate=subset.verified.mean(),mean_iterations_verified=verified.optimizer_iterations.mean(),
                            mean_serial_solver_seconds_per_case=subset.solve_seconds.sum()/len(first)))
    pd.DataFrame(per_seed).to_csv(run/"coverage_by_seed.csv",index=False)
    table=pd.DataFrame(summary)
    table.to_csv(run/"summary.csv",index=False)
    from src.model_validation.plot_draw_coverage import plot
    plot(run)
    print(table.to_string(index=False))

if __name__=="__main__":
    main()
