"""Rank MLP hyperparameters by independently verified validation transfers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path
import json
import shutil
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.machine_learning.diffusion import FEATURES, TARGETS
from src.model_validation.ml_output_validation import validate_case

MODEL_DIR = ROOT / "models"
LAYERS = ((64,), (128,), (128, 64), (128, 64, 32))
RATES = (0.0003, 0.001)
ALPHAS = (0.0001, 0.001)


def architecture(value):
    try:
        layers = tuple(int(size) for size in value.split("-"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Specify widths such as 128-64") from exc
    if not layers or min(layers) < 1:
        raise argparse.ArgumentTypeError("Layer widths must be positive")
    return layers


def load_partitions():
    raw = pd.read_csv(ROOT / "data/raw/all_transfers_combined.csv")
    valid = raw.converged.eq(1) & np.isfinite(raw[FEATURES + TARGETS]).all(axis=1)
    data = raw.loc[valid].reset_index(drop=True)
    split = pd.read_csv(ROOT / "data/processed/split_indices_16features_states.csv")
    if not np.array_equal(np.sort(split.dataset_row_index), np.arange(len(data))):
        raise ValueError("Filtered data and saved split disagree")
    return (data.iloc[split.loc[split.split.eq(key), "dataset_row_index"]] for key in ("train", "validation"))


def fit_trial(job):
    directory, name, layers, rate, alpha = job
    training, validation = load_partitions()
    xs, ys = StandardScaler(), StandardScaler()
    x = xs.fit_transform(training[FEATURES])
    y = ys.fit_transform(training[TARGETS])
    net = MLPRegressor(hidden_layer_sizes=layers, learning_rate_init=rate, alpha=alpha,
                       solver="adam", activation="relu", batch_size=256, max_iter=500,
                       early_stopping=False, random_state=42)
    start = perf_counter()
    with threadpool_limits(1):
        net.fit(x, y)
    duration = perf_counter() - start
    meta = dict(trial=name, layers="-".join(map(str, layers)), learning_rate=rate,
                alpha=alpha, epochs=net.n_iter_, fit_seconds=duration)
    model = dict(model=net, X_scaler=xs, y_scaler=ys, feature_columns=FEATURES,
                 target_columns=TARGETS, phase_encoding="sin_cos", phase_in_degrees=True,
                 config_snapshot=dict(net.get_params()))
    joblib.dump(model, directory / f"{name}.joblib", compress=3)
    return meta


def solve_case(record):
    row = pd.Series(record)
    res = validate_case(row, int(row.candidate_row_index), 10000, timeout_seconds=120)
    res["trial"] = record["trial"]
    for target in TARGETS:
        res["predicted_" + target] = row["predicted_" + target]
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-file", type=Path, help="validation_cases.csv from the diffusion run")
    parser.add_argument("--cases", type=int, default=128, help="Subset size when no case file is given")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--layers", nargs="+", type=architecture, default=LAYERS, help="Widths such as 64 128-64 128-64-32")
    parser.add_argument("--rates", nargs="+", type=float, default=RATES)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS, help="L2 regularization strengths")
    args = parser.parse_args()
    if not np.isfinite(args.rates).all() or min(args.rates)<=0 or not np.isfinite(args.alphas).all() or min(args.alphas)<0:
        parser.error("Learning rates must be positive and regularization strengths nonnegative")
    training, validation = load_partitions()
    if args.workers < 1 or not 1 <= args.cases <= len(validation):
        parser.error("Invalid worker or case count")
    if args.case_file:
        selected = pd.read_csv(args.case_file)
        ids = selected.candidate_row_index.to_numpy()
        if not len(ids) or len(np.unique(ids)) != len(ids) or not np.isin(ids, validation.index).all():
            parser.error("Case file must contain unique validation rows")
        if not np.array_equal(validation.loc[ids].transfer_name, selected.transfer_name):
            parser.error("Case identifiers disagree with the dataset")
    else:
        ids = np.sort(np.random.default_rng(42).choice(validation.index, args.cases, replace=False))
    run = ROOT / "results/model_validation/mlp_grid" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    models = run / "checkpoints"
    models.mkdir(parents=True)
    cases = validation.loc[ids].copy()
    cases["candidate_row_index"] = ids
    cases[["candidate_row_index","transfer_name","initial_phase","final_phase","final_orbit_number"]].to_csv(run/"validation_cases.csv",index=False)
    jobs = [(models, f"trial_{i:02d}", layers, rate, alpha)
            for i,(layers,rate,alpha) in enumerate(product(args.layers,args.rates,args.alphas),1)]
    settings=dict(train=len(training), validation=len(validation), shooting_cases=len(ids),
                  layers=args.layers, learning_rates=args.rates, alphas=args.alphas, training_seed=42,
                  batch_size=256, activation="relu", optimizer="adam", max_epochs=500,
                  shooting_max_evaluations=10000, replay_tolerance=1e-6,
                  rank_by=["verified cases descending","full-validation standardized RMSE ascending","trial ID ascending"])
    (run/"settings.json").write_text(json.dumps(settings,indent=2))
    print(f"Training {len(jobs)} configurations. Outputs: {run}",flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers,4)) as pool:
        trials = []
        for item in pool.map(fit_trial, jobs):
            trials.append(item)
            print(f"Trained {item['trial']} ({item['epochs']} epochs)",flush=True)

    # Score the existing model separately to distinguish a deployment baseline from a grid fit.
    deployed = joblib.load(MODEL_DIR / "mlp_costates_tof_16features_states.joblib")["model"]
    baseline = dict(trial="deployed_mlp", layers="-".join(map(str, deployed.hidden_layer_sizes)),
                    learning_rate=deployed.learning_rate_init, alpha=deployed.alpha,
                    epochs=np.nan,fit_seconds=np.nan)
    scores=[]
    metrics=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, threadpool_limits(1):
        for spec in [baseline]+trials:
            name=spec["trial"]
            file=(MODEL_DIR/"mlp_costates_tof_16features_states.joblib" if name=="deployed_mlp"
                  else models/f"{name}.joblib")
            m=joblib.load(file)
            yhat=m["model"].predict(m["X_scaler"].transform(validation[FEATURES]))
            estimates=m["y_scaler"].inverse_transform(yhat)
            truth=validation[TARGETS].to_numpy()
            errors=estimates-truth
            standardized_rmse=np.sqrt(np.mean((errors/training[TARGETS].std(ddof=0).to_numpy())**2))
            for j,target in enumerate(TARGETS):
                metrics.append(dict(trial=name,target=target,MAE=np.abs(errors[:,j]).mean(),
                                    RMSE=np.sqrt(np.mean(errors[:,j]**2))))
            batch=cases.copy()
            batch[["predicted_"+t for t in TARGETS]]=pd.DataFrame(estimates,index=validation.index).loc[ids].to_numpy()
            batch["trial"]=name
            results=pd.DataFrame(pool.map(solve_case,batch.to_dict("records"),chunksize=1))
            results.to_csv(run/f"{name}_shooting.csv",index=False)
            ok=results.loc[results.verified]
            scores.append(dict(**spec,verified=len(ok),cases=len(ids),coverage=len(ok)/len(ids),
                               mean_verified_iterations=ok.optimizer_iterations.mean(),
                               validation_standardized_rmse=standardized_rmse))
            ranking=pd.DataFrame(scores).sort_values(["verified","validation_standardized_rmse","trial"],
                                                      ascending=[False,True,True])
            ranking.to_csv(run/"leaderboard.csv",index=False)
            pd.DataFrame(metrics).to_csv(run/"target_errors.csv",index=False)
            print(f"{name}: {len(ok)}/{len(ids)} verified",flush=True)
    best=ranking.loc[ranking.trial.ne("deployed_mlp")].iloc[0]
    shutil.copyfile(models/f"{best.trial}.joblib",run/"best_mlp.joblib")
    print(ranking.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
