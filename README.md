# Predicting Initial Costates and Time of Flight for Earth–Moon Transfers with MLP and Conditional Diffusion Models


## Tune the MLP on validation data

From the project root, run:

~~~powershell
.\.venv\Scripts\python.exe src/model_validation/mlp_grid.py --cases 128 --workers 8
~~~

To use the exact cases from another run, provide its validation_cases.csv with `--case-file`. The default grid tests hidden widths 64, 128, 128–64, and 128–64–32, learning rates 0.0003 and 0.001, and L2 strengths 0.0001 and 0.001. Override the grid with `--layers`, `--rates`, and `--alphas`. Each model is fitted on the original training partition using ReLU, Adam, batch size 256, and training seed 42. Every candidate receives one shooting attempt per selected validation transfer. Ties in verified successes are broken by standardized prediction RMSE across the full validation partition. The existing MLP is evaluated alongside the grid.

Look in `results/model_validation/mlp_grid/<run>/` for `leaderboard.csv`, `target_errors.csv`, per-transfer shooting results, and `best_mlp.joblib`. The default orbit-pair runner continues to use the original checkpoint.

## Validate individual diffusion guesses

From the project root run:

~~~powershell
.\.venv\Scripts\python.exe src/model_validation/individual_draws.py --cases 32 --workers 4
~~~

The default pilot samples 32 distinct transfers without replacement from the original 4,253-row validation partition, with selection seed 42. Diffusion seeds 73, 74 and 75 each produce 16 guesses per transfer. Each draw initializes a separate shooting solve, followed by a tighter forward integration of the fitted trajectory. Both eight-component residual norms must be below 1e-6. The test partition is reserved. The validation partition was also used to select the trained checkpoint.

All attempts, refined costates and flight times, per-seed coverage, and settings are saved in `results/model_validation/individual_draws/<run>/`. Open `verified_solutions.csv` for the passing solutions. `summary.csv` reports the share of transfer–seed pairs with at least one verified solution among the first 1, 2, 4, 8 and 16 draws. Larger budgets reuse the same earlier draws. Several verified guesses may lead to the same trajectory. Solver time is summed per transfer; concurrent execution affects the timing. Increase `--cases` to expand the study.

## Plot or export an orbit-pair run

In VS Code choose **Run orbit pair (MLP + diffusion)** and press **F5**. From the project root in PowerShell, the equivalent command is:

~~~powershell
.\.venv\Scripts\python.exe run_orbit_pair.py --open-results
~~~

Both models predict the same 50 arrival phases. By default, shooting examines the first phase for each model. Use `--limit 5` for five phases, `--model diffusion` or `--model mlp` for one model. Diffusion uses the original MLP training split and generates and shoots one joint draw at a time per transfer, stopping at the first verified solution or after 16 attempts (seed 73). Use `--draws` to set the maximum attempts per phase, `--seed` to change the sampling stream, or `--all-draws` to run the exhaustive comparison. The deployed MLP uses three hidden layers (128, 64, 32), a learning rate of 0.001 and L2 strength of 0.001. It verified 113/128 validation transfers. With 16 draws, diffusion verified at least one solution for 361/384 transfer-seed pairs on the same 128 transfers.

Open `results/model_validation/orbit_pair_runs/latest.html` anytime to see the latest completed plot and download the CSVs without rerunning the optimizer. The left panel shows raw predicted paths; the right shows trajectories passing shooting and an independent eight-component replay residual below 1e-6. Each timestamped run retains its own report, shooting metrics, individual diffusion draws, and `trajectories.csv` with model, phase, stage, normalized time, rotating-frame state, mass, and costates.


**Donald Perpetua**

[Project repository on GitHub](https://github.com/donjperpetua/Predicting-Initial-Costates-and-Time-of-Flight-for-L1-L2-Halo-Orbit-Transfers-)

## Objective

Can a learned initial guess reduce the work needed to solve a low-thrust orbit transfer? This project predicts seven initial costates and time of flight for Earth–Moon halo-orbit transfers under the circular restricted three-body problem (CR3BP). It evaluates predictions by running single shooting and independently propagating each successful solution.

## Data and split

The experiment fixes departure orbit 12 of the southern L1 halo family and varies 50 arrival orbits of the southern L2 family. The 25 departure phases and 25 arrival phases give 31,250 combinations. The source archive contains 28,351 distinct converged transfers. Both benchmark models fit the same 19,845 training rows; 4,253 rows were reserved for validation and 4,253 for testing. The split is by row. Results describe interpolation within the sampled orbit families.

The 16 conditioning inputs are initial and final Jacobi constants, initial and final vertical amplitudes, and six rotating-frame state components at each endpoint. The eight outputs are the seven initial costates and normalized flight time. The example CSV also includes identifiers, target values and engine settings. Those extra columns support verification.

### Included data

The package includes the orbit workbooks in `data/orbits/catalogs/` and `data/orbits/full_families/`, all 24 original MAT archives in `data/transfers/phase_archives/`, and the combined training table in `data/raw/all_transfers_combined.csv`. The archive reader and orbit propagator resolve their paths from the installed project folder. To rebuild the combined CSV from the bundled archives, run `python src/orbital/data_combine2csv.py --output results/local/rebuilt_transfers.csv`.

## Models and shooting

The MLP used in the archived test benchmark has two hidden layers (128 and 64 units). The diffusion model uses a 128-by-128 denoiser conditioned on boundary features, a noisy target vector and the noise level. It operates on standardized costates and log flight time, learns to recover clean targets, and samples with 24 deterministic reverse updates from random initial noise. Input and target scalers are fitted on training rows. The validation score selects the diffusion checkpoint. Training and splitting use seed 42. The archived single-attempt test benchmark used seed 73 and averaged eight draws into one initial guess per transfer.

The matched benchmark uses SciPy hybrid root finding with a 450 residual-evaluation budget. A successful solve requires a positive flight time, finite physical trajectory, solver success, and a shooting residual norm below 1e-6. A separate DOP853 propagation must also satisfy the full eight-component terminal residual below 1e-6. The first six components constrain the terminal state; the last two constrain the terminal costates.

## Results

| Initialization | Converged / 4,253 | Rate | Mean trial iterations on success |
|---|---:|---:|---:|
| MLP | 3,441 | 80.91% | 29.93 |
| Conditional diffusion | 3,564 | 83.80% | 26.03 |

Diffusion converged on 123 additional cases overall, a gain of 2.89 percentage points with one optimizer attempt per transfer. Both methods succeeded on 3,132 transfers. Diffusion alone succeeded on 432 and the MLP alone on 309. Optimizer trial iterations include rejected trial steps and exclude finite-difference Jacobian probes. The comparison concerns the original training split. The additional 26,000-row diffusion checkpoint was trained in a separate experiment.

![Held-out shooting comparison](results/model_validation/benchmark/scipy_comparison.png)

The two trajectory plots in results/figures come from a separate 50-candidate phase sweep, using one MLP guess or up to eight draws from the 26,000-row diffusion checkpoint. The table above uses the full original test set.

## Quick start

From the repository root, create a Python 3.11 environment and install the tested package versions. On Windows PowerShell:

~~~powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py run_orbit_pair.py
& $py src/predict_transfers.py data/example_transfers.csv --output results/local/mlp_predictions.csv
& $py src/diffusion.py predict data/example_transfers.csv --model results/models/diffusion_original/conditional_diffusion.joblib --samples 16 --seed 73 --output results/local/diffusion_draws.csv
& $py src/model_validation/evaluate.py
~~~

The orbit-pair command plots the two halos, predicts 50 MLP guesses and verifies one transfer. It prints its output directory. Use `--limit 5` to verify five arrivals, or select **Run orbit pair (MLP + diffusion)** in VS Code.

On macOS or Linux, use python3.11 -m venv .venv and .venv/bin/python for the same Python commands. In VS Code, select this environment as the Python interpreter. The first prediction command writes 10 rows. The second writes 80 individual draws. The evaluation command regenerates the table and figure from the 8,506 archived optimizer outcomes.

## Train and test

From the project root, run:

~~~powershell
& $py src/train_mlp.py
& $py src/diffusion.py train --original-split
~~~

Training filters converged finite rows, scales inputs and targets, fits the models, and writes held-out metrics and predictions. MLP training also regenerates the saved split. Diffusion training takes the supplied split by default when --original-split is given. To repeat the separate 26,000-row experiment, run the diffusion training command without --original-split.

To rerun the original numerical benchmark on Windows, compile its small trajectory integration helper using the .NET Framework C# compiler, then run the Python driver:

~~~powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /optimize+ /out:src\model_validation\Integrate.exe src\model_validation\Integrate.cs
& $py src/model_validation/paired_benchmark.py --limit 2
& $py src/model_validation/paired_benchmark.py
& $py src/model_validation/evaluate.py --input results/model_validation/recomputed/scipy_results.csv
~~~

The limit applies to transfers per model. The full run attempts 8,506 solves and writes results/model_validation/recomputed/scipy_results.csv. The exact solver uses a compiled helper for the residual and Python for the independent replay. Numerical library versions and platforms can affect borderline cases. A Python-only trajectory inspector is also provided, for example:

~~~powershell
& $py src/inspect_transfers.py --input results/local/diffusion_draws.csv --limit 2 --samples-per-transfer 1 --out results/local/inspection
~~~

## Repository layout

- **data/** — orbit catalogs, original transfer archives, training CSV, example inputs and original row split.
- **src/** — model configuration, feature selection, filtering, training, prediction, and evaluation.
- **src/model_validation/** — Python shooting driver and numerical integration helper.
- **src/orbital/** — Python ports of the eight orbit-generation, MAT export, verification, and animation workflows. These workflows use the included halo-family spreadsheets and MAT archives. Run each script with --help to select the corresponding inputs.
- **results/** — trained checkpoints, per-target metrics, paired solver outcomes, and figures. New quick-start outputs go into results/local/.

### Resume interrupted diffusion validation

Stop the earlier validation process, then replace RUN_FOLDER with the existing timestamped folder name and run the following command from the project root.

~~~powershell
.\.venv\Scripts\python.exe src/model_validation/individual_draws.py --resume results/model_validation/individual_draws/RUN_FOLDER --workers 8
~~~

The runner checks the original checkpoint and validation cases, regenerates the seeded guesses, and skips attempts already saved. Each completed attempt is written immediately. Remaining attempts use a 120-second per-transfer limit, adjustable with `--timeout-seconds`. Timed-out attempts count as unverified and have a time-limit message in `attempts.csv`.

## Compare four methods for one southern halo orbit pair

From the project root in VS Code, change either orbit number in this command.

~~~powershell
.\.venv\Scripts\python.exe src/model_validation/compare_orbit_pair.py --initial-orbit 12 --final-orbit 24
~~~

Alternatively, choose **Compare four methods on an orbit pair** in Run and Debug and enter the two catalog numbers. The default grid contains 25 departure phases and 25 arrival phases. The feature generator rounds departure angles to whole degrees, as in the training catalog. Arrival angles are spaced by 14.4 degrees. Use `--departures` and `--phases` for smaller grids.

Each classical method starts a separate chain at each departure angle and visits arrival angles in ascending order. Until the first verified solution, both use the same reproducible random starts. Continuation reuses the last successful solution. Linearization adds a finite-difference terminal-state Jacobian correction from that solution. The MLP supplies one guess per pair. Diffusion supplies 16 guesses per pair from sampling seed 73 and shoots every guess individually. All four use identical correction and independent replay criteria (residual norms below 1e-6), with up to 10,000 evaluations and a 120-second deadline per attempt.

Each run writes to a new folder in `results/model_validation/orbit_pair_comparison`. The summary gives unique phase-pair coverage and elapsed wall time for each method run separately with eight workers. Timing includes model loading, prediction, unsuccessful attempts, shooting and independent verification. Shared feature preparation, pool startup, file output and plotting are excluded. Per-pair times in `phase_results.csv` sum all attempts and allocate batched prediction time equally across phase pairs. They differ from parallel wall time. The grid flags nominal orbit and phase identifiers present in training. This experiment measures performance across the selected orbit pair, including previously seen cases.
