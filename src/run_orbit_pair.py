"""Plot a southern halo orbit pair, predict MLP and diffusion seeds, and verify selected transfers."""
import argparse
import webbrowser
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dynamics.cr3bp import DB, orbit, orbit_row, positive, path, TARGETS
from src.dynamics.generate_50phase_feature_dataset import features
from src.model_validation.ml_output_validation import validate, inputs

ROOT = Path(__file__).resolve().parents[1]


from src.pair_report import trajectory, report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-orbit", type=positive, default=1, metavar="1..50",
                        help="arrival orbit in the southern L2 catalog (default: 1)")
    parser.add_argument("--initial-phase", type=float, default=0,
                        help="departure phase in degrees, rounded to a whole degree")
    parser.add_argument("--limit", type=positive, default=1,
                        help="number of arrival phases to verify, starting at 0 degrees (default: 1)")
    parser.add_argument("--database", type=Path, default=DB,
                        help="folder containing the two southern halo catalog spreadsheets")
    parser.add_argument("--out", type=Path, default=ROOT / "results/model_validation" / "orbit_pair_runs",
                        help="parent folder for timestamped runs")
    parser.add_argument("--model", choices=("both", "mlp", "diffusion"), default="both")
    parser.add_argument("--all-draws", action="store_true", help="Check every diffusion guess even after verification")
    parser.add_argument("--draws", type=positive, default=16, help="Maximum diffusion guesses per phase")
    parser.add_argument("--seed", type=int, default=73, help="Diffusion sampling seed")
    parser.add_argument("--open-results", action="store_true", help="Open the plot and data links in your browser")
    parser.set_defaults(initial_family="EML1S", initial_orbit=12, final_family="EML2S",
                        family_size=50, phases=50, isp=4170., acceleration=5e-3 / 3000)
    args = parser.parse_args()
    if max(args.final_orbit, args.limit) > 50:
        parser.error("--final-orbit and --limit must be in 1..50")
    model = ROOT / "models" / "mlp_costates_tof_16features_states.joblib"
    if args.model in ("both", "mlp") and not model.is_file():
        parser.error(f"Missing trained MLP: {model}")
    for family in ("L1", "L2"):
        catalog = args.database / f"Earth_Moon_Halo_Southern_{family}_50.xlsx"
        if not catalog.is_file():
            parser.error(f"Missing {catalog}. Use --database to select the catalog folder.")

    run = args.out.resolve() / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    print(f"Saving this run to {run}", flush=True)
    meta, values, departure, arrivals = features(args, args.final_orbit)
    pd.concat([meta, values], axis=1).to_csv(run / "features.csv", index=False)
    fig = plt.figure(figsize=(8, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    halos = []
    for family, number in ((args.initial_family, args.initial_orbit), (args.final_family, args.final_orbit)):
        xyz = orbit(orbit_row(family, number, args.database))
        halos.append(xyz)
        ax.plot(*xyz[:, :3].T, label=f"{family} orbit {number}")
    ax.scatter(*departure[:3], color="black", label="Departure")
    ax.scatter(*arrivals[:args.limit, :3].T, marker="*", color="crimson", label="Selected arrival targets")
    ax.set(xlabel="x [LU]", ylabel="y [LU]", zlabel="z [LU]", title="Earthâ€“Moon southern halo orbit pair")
    ax.set_aspect("equal")
    ax.legend()
    fig.savefig(run / "orbit_pair.png", dpi=160)
    plt.close(fig)
    print("Saved orbit_pair.png and 50 candidate feature rows.", flush=True)

    scripts = ROOT / "src/machine_learning"
    selected = ["MLP", "Diffusion"] if args.model == "both" else [args.model.capitalize() if args.model == "diffusion" else "MLP"]
    checks, paths = [], []
    for name in selected:
        prediction = run / f"{name.lower()}_predictions.csv"
        if name == "MLP":
            subprocess.run([sys.executable, str(scripts / "predict_transfers.py"), str(run / "features.csv"),
                            "--model", str(model), "--output", str(prediction)], check=True)
        elif not args.all_draws:
            from src.model_validation.first_verified_diffusion import load_worker, solve_pair
            from src.model_validation.compare_orbit_pair import PRED, REFINED

            checkpoint = model.parent / "diffusion_original" / "conditional_diffusion.joblib"
            load_worker(checkpoint)
            grid = pd.concat([meta, values], axis=1)
            for prefix in ("X0", "Xf"):
                for index, axis in enumerate(("x", "y", "z", "vx", "vy", "vz"), 1):
                    grid[f"{prefix}_{index}"] = grid[f"{prefix}_{axis}"]
            grid["initial_phase"] = grid.initial_phase_deg
            grid["final_phase"] = grid.final_phase_deg
            grid["candidate_row_index"] = grid.index
            attempts = []
            predictions = []
            for i, row in grid.head(args.limit).iterrows():
                case = solve_pair((i, row.to_dict()), args.seed, len(grid), args.draws, 120.)
                for attempt in case:
                    candidate = row.to_dict()
                    candidate.update({k: attempt[k] for k in [*PRED, "sample_id"]})
                    predictions.append(candidate)
                    x, goal, q, c, thrust = inputs(pd.Series(candidate))
                    if attempt["verified"]:
                        import numpy as np
                        fitted = np.array([attempt[k] for k in REFINED])
                        history = path(x, fitted, c, thrust)
                        paths.append(trajectory(name, "verified", i, attempt["sample_id"], row.final_phase, fitted[-1], history))
                    try:
                        history = path(x, q, c, thrust)
                    except (ValueError, ArithmeticError):
                        continue
                    paths.append(trajectory(name, "seed", i, attempt["sample_id"], row.final_phase, q[-1], history))
                attempts.extend(case)
            result = pd.DataFrame(attempts).assign(model=name)
            result.to_csv(run / "diffusion_shooting.csv", index=False)
            pd.DataFrame(predictions).to_csv(prediction, index=False)
            checks.append(result)
            print(f"Diffusion: {result.verified.sum()}/{args.limit} phases verified in {len(result)} draws.")
            continue
        else:
            checkpoint = model.parent / "diffusion_original" / "conditional_diffusion.joblib"
            subprocess.run([sys.executable, str(scripts / "diffusion.py"), "predict", str(run / "features.csv"),
                            "--model", str(checkpoint), "--samples", str(args.draws), "--seed", str(args.seed),
                            "--output", str(prediction)], check=True)
        frame = pd.read_csv(prediction)
        if name == "MLP":
            frame["candidate_row_index"] = frame.index
            frame["sample_id"] = 0
        frame = frame.loc[frame.candidate_row_index < args.limit].copy()
        frame["initial_phase"] = frame.initial_phase_deg
        frame["final_phase"] = frame.final_phase_deg
        for i, row in frame.iterrows():
            x, goal, q, c, thrust = inputs(row)
            try:
                history = path(x, q, c, thrust)
            except (ValueError, ArithmeticError) as exc:
                print(f"{name} phase {row.final_phase}: seed propagation failed: {exc}")
                continue
            paths.append(trajectory(name, "seed", int(row.candidate_row_index), int(row.sample_id), row.final_phase, q[-1], history))
        def collect(i, row, q, history):
            paths.append(trajectory(name, "verified", int(row.candidate_row_index), int(row.sample_id), row.final_phase, q[-1], history))
        result = validate(frame, run / f"{name.lower()}_shooting.csv", 10000, on_replay=collect)
        result.insert(0, "model", name)
        checks.append(result)
        print(f"{name}: {result.verified.sum()}/{len(result)} independently verified.", flush=True)
    report(run, pd.concat(checks, ignore_index=True), paths, halos, departure, arrivals[:args.limit])
    print(f"Latest plot and data: {run.parent / 'latest.html'}")
    if args.open_results:
        webbrowser.open((run / "index.html").as_uri())


if __name__ == "__main__":
    main()
