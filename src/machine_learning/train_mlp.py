"""Train configurable multi-output MLP and save model/scalers/metadata."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.machine_learning.common import selected_feature_columns, engineer_features, finite_mask


def main():
    if not config.DATA_PATH.exists():
        raise FileNotFoundError(f"Missing dataset: {config.DATA_PATH}")
    df = engineer_features(pd.read_csv(config.DATA_PATH))
    feature_cols, target_cols = selected_feature_columns(), config.TARGET_COLUMNS

    missing = [c for c in feature_cols + target_cols if c not in df]
    if missing:
        raise KeyError(f"Missing configured columns: {missing}")
    if config.FILTER_CONVERGED_ONLY:
        df = df[df[config.CONVERGED_COLUMN] == config.CONVERGED_VALUE].copy()
    df = df.loc[finite_mask(df, feature_cols + target_cols)].reset_index(drop=True)

    fractions = np.array([config.TRAIN_FRACTION, config.VALIDATION_FRACTION, config.TEST_FRACTION])
    if not np.isclose(fractions.sum(), 1.0) or np.any(fractions <= 0):
        raise ValueError("Train/validation/test fractions must be positive and sum to 1.")

    # Split IDs refer to positions after filtering and resetting the index.
    indices = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        indices, test_size=1-config.TRAIN_FRACTION, random_state=config.RANDOM_STATE
    )
    val_share_of_temp = config.VALIDATION_FRACTION / (
        config.VALIDATION_FRACTION + config.TEST_FRACTION
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=1-val_share_of_temp, random_state=config.RANDOM_STATE
    )

    X, y = df[feature_cols], df[target_cols]
    X_scaler, y_scaler = StandardScaler(), StandardScaler()
    # Fit both scalers on training rows only so held-out transfers cannot influence the feature or
    # target scales.
    Xtr = X_scaler.fit_transform(X.iloc[train_idx])
    Xval = X_scaler.transform(X.iloc[val_idx])
    Xtest = X_scaler.transform(X.iloc[test_idx])
    ytr = y_scaler.fit_transform(y.iloc[train_idx])
    yval = y_scaler.transform(y.iloc[val_idx])

    if config.MODEL_TYPE.lower() != "mlp":
        raise ValueError(f"Unsupported MODEL_TYPE={config.MODEL_TYPE}")
    model = MLPRegressor(
        hidden_layer_sizes=config.HIDDEN_LAYER_SIZES,
        activation=config.ACTIVATION, solver="adam", alpha=config.ALPHA,
        batch_size=config.BATCH_SIZE, learning_rate_init=config.LEARNING_RATE,
        max_iter=config.MAX_ITER, early_stopping=config.EARLY_STOPPING,
        random_state=config.RANDOM_STATE, verbose=True,
    )

    print(f"Training on {len(train_idx):,}; validation {len(val_idx):,}; test {len(test_idx):,}")
    start = time.time()
    model.fit(Xtr, ytr)
    train_seconds = time.time() - start

    def metrics(split, xscaled, ytrue, idx):
        pred = y_scaler.inverse_transform(model.predict(xscaled))
        truth = ytrue.iloc[idx].to_numpy()
        rows = []
        for j, name in enumerate(target_cols):
            rows.append({
                "split": split, "target": name,
                "MAE": mean_absolute_error(truth[:, j], pred[:, j]),
                "RMSE": np.sqrt(mean_squared_error(truth[:, j], pred[:, j])),
                "R2": r2_score(truth[:, j], pred[:, j]),
            })
        return pd.DataFrame(rows), pred

    val_metrics, _ = metrics("validation", Xval, y, val_idx)
    test_metrics, test_pred = metrics("test", Xtest, y, test_idx)
    all_metrics = pd.concat([val_metrics, test_metrics], ignore_index=True)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_metrics.to_csv(config.METRICS_PATH, index=False)

    artifacts = {
        "model": model, "X_scaler": X_scaler, "y_scaler": y_scaler,
        "feature_columns": feature_cols, "target_columns": target_cols,
        "phase_encoding": config.PHASE_ENCODING,
        "phase_in_degrees": config.PHASE_IN_DEGREES,
        "config_snapshot": {
            "hidden_layer_sizes": config.HIDDEN_LAYER_SIZES,
            "random_state": config.RANDOM_STATE,
        },
    }
    joblib.dump(artifacts, config.MODEL_PATH)

    # Prediction table preserves the source fields needed for optimizer verification.
    id_cols = [c for c in [
        "source_file", "transfer_name", "transfer_index",
        "initial_orbit_number", "final_orbit_number",
        "initial_phase", "final_phase", "initial_jacobi", "final_jacobi",
        "initial_Az", "final_Az", "c_n", "T_n",
        *[f"X0_{i}" for i in range(1,7)], *[f"Xf_{i}" for i in range(1,7)],
        "converged",
    ] if c in df.columns]
    out = df.iloc[test_idx][id_cols].reset_index(drop=True).copy()
    out["dataset_row_index"] = test_idx
    for j, name in enumerate(target_cols):
        out[f"actual_{name}"] = y.iloc[test_idx][name].to_numpy()
        out[f"predicted_{name}"] = test_pred[:, j]
    out.to_csv(config.PREDICTION_PATH, index=False)

    split_df = pd.DataFrame({
        "dataset_row_index": np.concatenate([train_idx, val_idx, test_idx]),
        "split": (["train"]*len(train_idx) + ["validation"]*len(val_idx) + ["test"]*len(test_idx))
    })
    config.SPLIT_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(config.SPLIT_INDEX_PATH, index=False)

    print(f"Training seconds: {train_seconds:.1f}")
    print(all_metrics.to_string(index=False))
    print(f"Model: {config.MODEL_PATH}")
    print(f"Predictions: {config.PREDICTION_PATH}")
    print(f"Metrics: {config.METRICS_PATH}")


if __name__ == "__main__":
    main()
