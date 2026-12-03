"""Train a conditional clean-target diffusion denoiser and sample via DDIM."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FEATURES = ["initial_jacobi", "final_jacobi", "initial_Az", "final_Az",
            *[f"X0_{i}" for i in range(1, 7)], *[f"Xf_{i}" for i in range(1, 7)]]
TARGETS = [f"costate_{i}" for i in range(1, 8)] + ["time_of_flight"]
TRAINED = PROJECT / "models" / "diffusion_original"


def network_inputs(x, noisy, angle):
    angle = np.broadcast_to(angle, (len(x), 1))
    return np.column_stack((x, noisy, np.cos(angle), np.sin(angle))).astype("float32")


def draw(model, x, rng):
    # Cosine schedule includes pure noise and clean data as exact endpoints.
    state = rng.normal(size=(len(x), len(model["targets"])))
    angles = model["angles"]
    for step in range(len(angles) - 1, 0, -1):
        angle, previous = angles[step], angles[step - 1]
        clean = model["net"].predict(network_inputs(x, state, angle))
        # Recover the noise implied by the predicted clean target and reuse it at the next angle
        # (deterministic DDIM).
        noise = (state - np.cos(angle) * clean) / np.sin(angle)
        state = np.cos(previous) * clean + np.sin(previous) * noise
    physical = model["ys"].inverse_transform(state)
    physical[:, -1] = np.exp(physical[:, -1])
    if not np.isfinite(physical).all():
        raise ValueError("Nonfinite diffusion sample")
    return physical


def ensemble(model, x, seed, count):
    rng = np.random.default_rng(seed)
    return sum(draw(model, x, rng) for _ in range(count)) / count


def train(args):
    sys.path[:0] = [str(args.project), str(args.project / "src/machine_learning")]
    import config
    from src.machine_learning.common import finite_mask

    raw = pd.read_csv(config.DATA_PATH)
    features, targets = FEATURES, TARGETS
    frame = raw.loc[raw["converged"].eq(1) & finite_mask(raw, features + targets)]
    split = pd.read_csv(args.project / "data/processed/split_indices_16features_states.csv")
    ids = split.dataset_row_index.to_numpy()
    if (set(split.split) != {"train", "validation", "test"} or
            not np.array_equal(np.sort(ids), np.arange(len(frame)))):
        raise ValueError("Saved split must partition the filtered dataset exactly")
    tr, va, te = [ids[split.split == name] for name in ("train", "validation", "test")]
    # Preserve the MLP's training rows and retain independent subsets of its
    # validation and test partitions for like-for-like evaluation.
    if not args.original_split:
        remaining = len(frame) - args.train_rows
        nval, ntest = remaining // 2, remaining - remaining // 2
        if not (1 <= nval <= len(va) and 2 <= ntest <= len(te) and len(tr) <= args.train_rows):
            raise ValueError("Requested count cannot preserve a validation and common test set")
        tr = np.concatenate([tr, va[nval:], te[ntest:]])
        va, te = va[:nval], te[:ntest]
    if args.out is None:
        name = "diffusion_original" if args.original_split else f"diffusion_{len(tr)}"
        args.out = args.project / "models" / name
    print(f"Training on {len(tr):,} transfers; validation {len(va):,}; test {len(te):,}", flush=True)
    y = frame[targets].to_numpy(copy=True)
    if targets[-1] != "time_of_flight" or np.any(y[:, -1] <= 0):
        raise ValueError("Expected positive time_of_flight as final target")
    truth = y.copy()
    # Train on log flight time so reversing the transform yields positive durations.
    y[:, -1] = np.log(y[:, -1])
    xs = StandardScaler().fit(frame.iloc[tr][features])
    ys = StandardScaler().fit(y[tr])
    x = xs.transform(frame[features]).astype("float32")
    y = ys.transform(y).astype("float32")
    rng = np.random.default_rng(config.RANDOM_STATE)
    net = MLPRegressor(hidden_layer_sizes=(128, 128), batch_size=256,
                       learning_rate_init=0.001, random_state=config.RANDOM_STATE)
    angles = np.linspace(0, np.pi / 2, 25)
    model = dict(features=features, targets=targets, xs=xs, ys=ys, angles=angles,
                 phase_cols=[], degrees=False, split_counts=[len(tr), len(va), len(te)])
    best = np.inf
    for epoch in range(1, args.epochs + 1):
        angle = rng.choice(angles[1:], size=(len(tr), 1))
        noisy = np.cos(angle) * y[tr] + np.sin(angle) * rng.normal(size=y[tr].shape)
        net.partial_fit(network_inputs(x[tr], noisy, angle), y[tr])
        if epoch % 5 == 0 or epoch == args.epochs:
            model["net"] = net
            pred = ensemble(model, x[va], 17, 2)
            scale = np.maximum(truth[tr].std(axis=0), 1e-12)
            score = np.mean(((pred - truth[va]) / scale) ** 2)
            print(f"Epoch {epoch:3d}  validation standardized MSE {score:.5f}", flush=True)
            if score < best:
                best, best_net, best_epoch = score, deepcopy(net), epoch
    model.update(net=best_net, epoch=best_epoch)
    args.out.mkdir(parents=True, exist_ok=True)
    partitions = pd.concat([pd.DataFrame(dict(dataset_row_index=i, source_csv_row_index=frame.index[i],
                                               split=name)) for i, name in
                            ((tr, "train"), (va, "validation"), (te, "test"))])
    partitions.to_csv(args.out / "training_split.csv", index=False)
    joblib.dump(model, args.out / "conditional_diffusion.joblib", compress=3)
    pred = ensemble(model, x[te], 73, 8)
    err = pred - truth[te]
    metrics = pd.DataFrame(dict(target=targets, MAE=np.mean(abs(err), axis=0),
                                RMSE=np.sqrt(np.mean(err**2, axis=0)),
                                R2=r2_score(truth[te], pred, multioutput="raw_values")))
    metrics.to_csv(args.out / "diffusion_metrics.csv", index=False)
    result = frame.iloc[te].rename(columns={k: "actual_" + k for k in targets}).copy()
    result["dataset_row_index"] = te
    result["source_csv_row_index"] = result.index
    for j, target in enumerate(targets):
        result["predicted_" + target] = pred[:, j]
    result.to_csv(args.out / "diffusion_test_predictions.csv", index=False)
    print("Train/validation/test", len(tr), len(va), len(te), "selected epoch", best_epoch)
    print(metrics.to_string(index=False))


def predict(args):
    model = joblib.load(args.model)
    rows = pd.read_csv(args.csv)
    for prefix in ("X0", "Xf"):
        for index, component in enumerate(("x", "y", "z", "vx", "vy", "vz"), start=1):
            feature = f"{prefix}_{index}"
            source = f"{prefix}_{component}"
            if feature in model["features"] and feature not in rows and source in rows:
                rows[feature] = rows[source]
    for col in model["phase_cols"]:
        angle = np.deg2rad(rows[col]) if model["degrees"] else rows[col]
        rows[col + "_sin"], rows[col + "_cos"] = np.sin(angle), np.cos(angle)
    features = rows[model["features"]]
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Input features must be finite")
    x = model["xs"].transform(features)
    rng = np.random.default_rng(args.seed)
    outputs = []
    for sample in range(args.samples):
        frame = rows.copy()
        frame["candidate_row_index"], frame["sample_id"] = rows.index, sample
        values = draw(model, x, rng)
        for j, target in enumerate(model["targets"]):
            frame["predicted_" + target] = values[:, j]
        outputs.append(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(outputs).to_csv(args.output, index=False)
    print(f"Saved {len(rows) * args.samples:,} guesses to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--project", type=Path, default=PROJECT)
    fit.add_argument("--epochs", type=int, default=150)
    partition = fit.add_mutually_exclusive_group()
    partition.add_argument("--original-split", action="store_true", help="Use the saved MLP training, validation and test partitions")
    partition.add_argument("--train-rows", type=int, default=26000)
    fit.add_argument("--out", type=Path, help="Destination directory, defaults to a split-specific folder under models")
    sample = commands.add_parser("predict")
    sample.add_argument("csv", type=Path)
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--model", type=Path, default=TRAINED / "conditional_diffusion.joblib")
    sample.add_argument("--samples", type=int, default=16)
    sample.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if getattr(args, "epochs", 1) < 1 or getattr(args, "samples", 1) < 1:
        parser.error("Epoch and sample counts must be positive")
    with threadpool_limits(limits=2):
        (train if args.command == "train" else predict)(args)
