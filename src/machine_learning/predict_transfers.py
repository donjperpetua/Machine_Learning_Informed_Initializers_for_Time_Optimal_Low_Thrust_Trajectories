"""Predict costates/time of flight for a candidate transfer CSV."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
import pandas as pd
import numpy as np
import joblib
from src.machine_learning.common import engineer_features, finite_mask


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", help="CSV with candidate transfer rows and configured input features")
    parser.add_argument("--output", default=str(config.PREDICTION_DIR / "candidate_predictions.csv"))
    parser.add_argument("--model", default=str(config.MODEL_PATH))
    args = parser.parse_args()

    artifacts = joblib.load(args.model)
    df = engineer_features(pd.read_csv(args.input_csv), model=artifacts)
    features, targets = artifacts["feature_columns"], artifacts["target_columns"]
    missing = [c for c in features if c not in df]
    if missing:
        raise KeyError(f"Candidate CSV missing model features: {missing}")
    valid = finite_mask(df, features)
    if not valid.all():
        print(f"Skipping {int((~valid).sum())} rows with invalid features.")
    candidates = df.loc[valid].copy()
    Xscaled = artifacts["X_scaler"].transform(candidates[features])
    pred = artifacts["y_scaler"].inverse_transform(artifacts["model"].predict(Xscaled))
    for j, name in enumerate(targets):
        candidates[f"predicted_{name}"] = pred[:, j]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(args.output, index=False)
    print(f"Predicted {len(candidates):,} rows -> {args.output}")


if __name__ == "__main__":
    main()
