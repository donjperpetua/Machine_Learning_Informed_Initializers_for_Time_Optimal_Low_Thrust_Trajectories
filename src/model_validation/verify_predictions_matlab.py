"""Optional MATLAB Engine bridge for optimizer verification.

Requires MATLAB Engine for Python installed in the active Python environment.
MATLAB must expose config.MATLAB_FUNCTION with the documented interface in README.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
import pandas as pd
import numpy as np


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(config.PREDICTION_PATH))
    parser.add_argument("--output", default=str(config.PROJECT_ROOT / "results/model_validation/optimizer_results.csv"))
    parser.add_argument("--matlab-path", default=None, help="Optional folder containing MATLAB function")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of rows for a smoke test")
    args = parser.parse_args()

    try:
        import matlab.engine
        import matlab
    except ImportError as exc:
        raise RuntimeError("MATLAB Engine API is not installed in this Python environment.") from exc

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit).copy()
    required = [f"predicted_costate_{i}" for i in range(1,8)] + ["predicted_time_of_flight"]
    missing = [c for c in required if c not in df]
    if missing:
        raise KeyError(f"Prediction file missing: {missing}")

    eng = matlab.engine.start_matlab()
    try:
        if args.matlab_path:
            eng.addpath(args.matlab_path, nargout=0)
        fn = getattr(eng, config.MATLAB_FUNCTION)
        rows = []
        for i, row in df.iterrows():
            costates = matlab.double([[float(row[f"predicted_costate_{j}"])] for j in range(1,8)])
            tof = float(row["predicted_time_of_flight"])
            try:
                # MATLAB function should return a struct with fields:
                # converged, iterations, residual, objective, optimized_costates, optimized_time_of_flight
                result = fn(costates, tof, nargout=1)
                rows.append({
                    "prediction_row": int(i),
                    "optimizer_converged": bool(result["converged"]),
                    "optimizer_iterations": float(result["iterations"]),
                    "optimizer_residual": float(result["residual"]),
                    "optimizer_objective": float(result["objective"]),
                    "optimizer_time_of_flight": float(result["optimized_time_of_flight"]),
                    **{f"optimizer_costate_{j}": float(result["optimized_costates"][j-1][0]) for j in range(1,8)},
                    "optimizer_error": "",
                })
            except Exception as exc:
                rows.append({"prediction_row": int(i), "optimizer_converged": False,
                             "optimizer_error": str(exc)})
            if (len(rows) % 25) == 0:
                print(f"Verified {len(rows)} / {len(df)}")
        out = pd.DataFrame(rows)
        merged = pd.concat([df.reset_index(drop=True), out], axis=1)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(args.output, index=False)
        print(f"Saved optimizer verification: {args.output}")
    finally:
        eng.quit()


if __name__ == "__main__":
    main()
