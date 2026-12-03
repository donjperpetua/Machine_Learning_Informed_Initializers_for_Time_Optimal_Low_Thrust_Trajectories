"""Compare four initializers on a matched southern halo orbit phase grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from hashlib import sha256
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dynamics.cr3bp import TARGETS, X0, XF, shooting_deadline
from src.dynamics.generate_50phase_feature_dataset import features, orbit_options
from src.machine_learning.diffusion import FEATURES, draw
from src.model_validation.ml_output_validation import validate_case
from src.transfers.traj_generation import predict_delta

MODELS = ROOT / "models"
METHODS = ("Continuation", "Linearization", "MLP", "Diffusion")
PRED = ["predicted_" + name for name in TARGETS]
REFINED = [f"refined_costate_{i}" for i in range(1, 8)] + ["optimized_TOF"]


def measure(row, guess, sample, method, limit):
    values = dict(row)
    values.update(zip(PRED, guess))
    values["sample_id"] = sample
    start = perf_counter()
    result = validate_case(pd.Series(values), row["candidate_row_index"], 10000, timeout_seconds=limit)
    result.update(zip(PRED, guess))
    result.update(method=method, solve_seconds=perf_counter() - start)
    return result


def classical(rows, method, seed, limit):
    results = []
    previous = previous_goal = None
    for row in rows:
        idx = row["candidate_row_index"]
        start = perf_counter()
        goal = np.array([row[k] for k in XF])
        source = "cold"
        error = ""
        guess = np.r_[np.random.default_rng([seed, idx]).uniform(-1, 1, 7), 1.]
        if previous is not None:
            guess = previous.copy()
            source = "previous verified"
            if method == "Linearization":
                token = shooting_deadline.set(start + limit)
                try:
                    guess += predict_delta(np.array([row[k] for k in X0]), previous,
                                           goal - previous_goal, row["c_n"], row["T_n"])
                    source = "linear correction"
                except (TimeoutError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    error = str(exc)
                finally:
                    shooting_deadline.reset(token)
        if error:
            result = {k: row[k] for k in ("candidate_row_index", "initial_phase", "final_phase")}
            result.update(method=method, sample_id=0, verified=False, error_message=error, solve_seconds=0.)
        else:
            result = measure(row, guess, 0, method, max(1e-9, limit - (perf_counter() - start)))
        if result["verified"]:
            previous = np.array([result[k] for k in REFINED])
            previous_goal = goal
        result.update(seed_source=source, phase_seconds=perf_counter()-start)
        results.append(result)
    return results


def learned(task, method, limit):
    row, guesses = task
    attempts = []
    for sample, guess in enumerate(guesses):
        result = measure(row, guess, sample, method, limit)
        result["phase_seconds"] = result["solve_seconds"]
        attempts.append(result)
    return attempts


def warm_worker(i):
    global blas_limit
    blas_limit = threadpool_limits(1)
    return i


def training_overlap(grid):
    data = pd.read_csv(ROOT / "data/raw/all_transfers_combined.csv")
    frame = data.loc[data.converged.eq(1) & np.isfinite(data[FEATURES + TARGETS]).all(axis=1)].reset_index(drop=True)
    split = pd.read_csv(ROOT / "data/processed/split_indices_16features_states.csv")
    assert np.array_equal(np.sort(split.dataset_row_index), np.arange(len(frame)))
    keys = ["initial_orbit_number", "final_orbit_number", "initial_phase", "final_phase"]
    known = frame.iloc[split.loc[split.split.eq("train"), "dataset_row_index"]][keys].round(6)
    return pd.MultiIndex.from_frame(grid[keys].round(6)).isin(pd.MultiIndex.from_frame(known))


def phase_report(out, phases):
    groups = phases.groupby(["method", "in_training"]).verified.agg(["sum", "size", "mean"])
    groups.rename(columns={"sum":"verified","size":"phase_pairs","mean":"convergence_rate"}).to_csv(out/"training_overlap_results.csv")
    from matplotlib.colors import ListedColormap, Normalize
    norm = Normalize(0, phases.phase_seconds.max() or 1)
    fig, axes = plt.subplots(2, 4, figsize=(15,7), sharex=True, sharey=True, layout="constrained")
    for col, method in enumerate(METHODS):
        subset = phases.loc[phases.method.eq(method)]
        for row, metric in enumerate(("verified", "phase_seconds")):
            ax=axes[row,col]
            matrix=subset.pivot(index="initial_phase",columns="final_phase",values=metric)
            image=ax.imshow(matrix.to_numpy(dtype=float), origin="lower", aspect="auto",
                            cmap=ListedColormap(["#eeeeee","#246689"]) if row==0 else "viridis",
                            norm=Normalize(0,1) if row==0 else norm)
            for axis, angles in ((ax.xaxis,matrix.columns), (ax.yaxis,matrix.index)):
                ticks=np.unique(np.linspace(0,len(angles)-1,min(5,len(angles)),dtype=int))
                axis.set_ticks(ticks)
                axis.set_ticklabels([f"{angles[t]:g}" for t in ticks])
            if row==0:
                ax.set_title(method)
            else:
                ax.set_xlabel("Arrival phase (deg)")
            if col==0:
                ax.set_ylabel("Departure phase (deg)")
    fig.colorbar(image,ax=axes[1,:],label="Seconds per phase pair")
    fig.suptitle("Verification (blue = verified, gray = unsuccessful) and time per phase pair")
    fig.savefig(out/"phase_comparison.png",dpi=170)
    plt.close(fig)


def runtime_info():
    return dict(platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(),
                python=platform.python_version(), packages={k:version(k) for k in
                ("numpy","scipy","scikit-learn","pandas","threadpoolctl")})

def run(args):
    out = args.out / f"{args.initial_orbit}-{args.final_orbit}_{datetime.now():%Y%m%d-%H%M%S-%f}"
    out.mkdir(parents=True)
    (out/"runtime.json").write_text(json.dumps(runtime_info(), indent=2))
    grid_parts = []
    for phase in np.arange(args.departures) * 360 / args.departures:
        args.initial_phase = phase
        meta, frame, _, _ = features(args, args.final_orbit)
        rows = pd.concat([meta, frame], axis=1)
        rows["initial_phase"] = rows.initial_phase_deg
        rows["final_phase"] = rows.final_phase_deg
        for names, prefix in ((X0, "X0"), (XF, "Xf")):
            rows[names] = rows[[prefix + "_" + axis for axis in ("x","y","z","vx","vy","vz")]].values
        grid_parts.append(rows)
    grid = pd.concat(grid_parts, ignore_index=True)
    grid["candidate_row_index"] = grid.index
    grid["in_training"] = training_overlap(grid)
    grid.to_csv(out / "phase_grid.csv", index=False)
    files = {"MLP": MODELS/"mlp_costates_tof_16features_states.joblib",
             "Diffusion": MODELS/"diffusion_original/conditional_diffusion.joblib"}
    (out/"settings.json").write_text(json.dumps(dict(initial_orbit=args.initial_orbit, final_orbit=args.final_orbit,
        departures=args.departures, arrivals=args.phases, draws=args.draws, seed=args.seed, workers=args.workers,
        timeout_seconds=args.timeout, max_evaluations=10000, verification_tolerance=1e-6,
        checkpoint_sha256={k:sha256(v.read_bytes()).hexdigest() for k,v in files.items()}), indent=2))
    records = grid.to_dict("records")
    summary, details = [], []
    print(f"Writing {len(grid)} phase pairs to {out}", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=warm_worker, initargs=(0,)) as pool, threadpool_limits(1):
        list(pool.map(warm_worker, range(args.workers)))
        for method in METHODS:
            start = perf_counter()
            setup_seconds = 0.
            if method in ("Continuation","Linearization"):
                tasks = [records[i:i+args.phases] for i in range(0,len(grid),args.phases)]
                fn = partial(classical,method=method,seed=args.seed,limit=args.timeout)
            else:
                model = joblib.load(files[method])
                if method == "Diffusion":
                    x = model["xs"].transform(grid[FEATURES])
                    rng = np.random.default_rng(args.seed)
                    guesses = np.stack([draw(model,x,rng) for _ in range(args.draws)], axis=1)
                else:
                    x = model["X_scaler"].transform(grid[model["feature_columns"]])
                    guesses = model["y_scaler"].inverse_transform(model["model"].predict(x))[:,None,:]
                tasks = zip(records,guesses)
                fn = partial(learned,method=method,limit=args.timeout)
                setup_seconds = perf_counter()-start
            attempts = []
            finished = 0
            next_update = 50
            for batch in pool.map(fn, tasks):
                attempts.extend(batch)
                finished += len({r["candidate_row_index"] for r in batch})
                if finished >= next_update:
                    print(f"{method}: checked {finished}/{len(grid)} phase pairs", flush=True)
                    next_update = finished + 50
            elapsed = perf_counter()-start
            attempts = pd.DataFrame(attempts)
            attempts.to_csv(out/f"{method.lower()}_attempts.csv",index=False)
            phases = attempts.groupby("candidate_row_index").agg(verified=("verified","any"),
                attempts=("verified","size"),verified_attempts=("verified","sum"),
                phase_seconds=("phase_seconds","sum")).reset_index().merge(
                grid[["candidate_row_index","initial_phase","final_phase","in_training"]],validate="one_to_one")
            phases["method"] = method
            phases["phase_seconds"] += setup_seconds/len(grid)
            details.append(phases)
            summary.append(dict(method=method,verified=int(phases.verified.sum()),pairs=len(grid),
                convergence_rate=phases.verified.mean(),attempts=len(attempts),wall_seconds=elapsed,
                setup_seconds=setup_seconds,mean_phase_seconds=phases.phase_seconds.mean()))
            pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
            pd.concat(details).to_csv(out/"phase_results.csv",index=False)
            print(f"{method}: {phases.verified.sum()}/{len(grid)} verified in {elapsed:.1f} s",flush=True)
    phase_report(out, pd.concat(details))
    table=pd.DataFrame(summary)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,values,label in [(axes[0],100*table.convergence_rate,"Phase pairs verified (%)"),
                            (axes[1],table.wall_seconds/60,"Total elapsed time (min)")]:
        bars=ax.bar(table.method,values,color=["#697989","#be783e","#28679e","#368473"])
        ax.bar_label(bars,fmt="%.1f",padding=2)
        ax.margins(y=.15)
        ax.tick_params(axis="x",rotation=20)
        ax.set_ylabel(label)
    fig.suptitle(f"Southern halo transfer {args.initial_orbit} to {args.final_orbit} | {len(grid)} phase pairs")
    fig.savefig(out/"comparison.png",dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    orbit_options(parser)
    parser.set_defaults(out=ROOT/"results/model_validation/orbit_pair_comparison", phases=25)
    parser.add_argument("--final-orbit",type=int,default=24)
    parser.add_argument("--departures",type=int,default=25)
    parser.add_argument("--draws",type=int,default=16)
    parser.add_argument("--seed",type=int,default=73)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--timeout",type=float,default=120.)
    args=parser.parse_args()
    if not 1 <= args.departures <= 360 or min(args.draws,args.workers)<1 or not 0<args.timeout<float("inf") or args.seed<0:
        parser.error("Invalid grid, seed, worker count, draw count or timeout")
    run(args)
