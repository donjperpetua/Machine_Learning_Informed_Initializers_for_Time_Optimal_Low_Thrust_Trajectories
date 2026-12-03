# Machine Learning-Informed Initializers for Time-Optimal Low Thrust Trajectories
Machine Learning pipeline developed by Donald Perpetua to predict initial costates and time of flight for indirect optimal control of time-optimal low thrust transfers for periodic orbits in the Earth-Moon system. Engine parameters are restricted to an Isp of 4170 s and a thrust-to-mass ratio of 1.667e-6 km/s^2. All units normalized in canonical CR3BP units for the Earth-Moon system. Orbital regime constrained to an L1 southern halo orbit and 50 L2 southern halo orbits. Each orbit is discretized into 25 phases, and each phase pair within each orbit pair is solved for using continuation schemes and linearization from prior solutions. Current trajectory bundle contains 28,351 converged trajectories. Each trajectory contains orbital parameters (Jacobi constant, C, and maximum out-of-plane amplitude, A_z, departure and arrival phases, departure and arrival position and velocity states, as well as the costate and time-of-flight solution from single-shooting nonlinear programming. Learned initializers include multilayer perceptron (MLP) and conditional diffusion models to predict initial guesses for the single-shooting optimization process. These were tested individually and as warm-starters and retry methods with classical continuation and linear predictor schemes. 

# Results and major findings
Familiar orbit pair (12 → 24). On the 225 held-out phase pairs, 16-draw conditional diffusion (CDM) achieved the highest coverage at 212/225 (94.2%), followed by eight-draw CDM (89.3%), linearization (88.4%), continuation (86.7%), and the MLP (70.2%). On the full 625-pair grid, 16-draw CDM took 18 min 2 s, compared with 32.8 s for linearization.
Unseen neighboring departure orbits. The MLP successfully initialized all 40 continuation chains. MLP-started continuation verified 316/400 transfers (79.0%) in 46.4 s, compared with 210/400 (52.5%) in 28.5 s for standalone continuation. That yielded 106 additional verified transfers in 17.9 additional seconds. Diffusion-started continuation with retries achieved the highest coverage (94%) at a higher computational cost.
NRHO-to-NRHO transfer (50 → 50). Both the MLP and CDM produced initial guesses that led to verified transfers, even though orbit 50 had 3.66 times the vertical amplitude of training departure orbit 12. This demonstrates that both learned initializers generalized to this orbit pair.
## 1. First-time setup

Install Python 3.11. Open PowerShell in the project folder containing
`requirements.txt`, `run_orbit_pair.py`, `src`, `models`, and `data`, then run:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

If the Windows `py` launcher is unavailable, use the path to your Python 3.11
executable for the first command. The commands below use the environment's
interpreter directly. The repository includes the orbit catalogs, transfer
archives, training CSV, and trained MLP and diffusion models.

To try both supplied models before training anything, run:

~~~powershell
.\.venv\Scripts\python.exe run_orbit_pair.py
~~~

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


This project trains a multi-output regression model to predict seven initial costates
and initial time of flight, then exports predictions for indirect-optimizer checks.

## Start here in VS Code

Open the inner folder containing `run_orbit_pair.py`, `src`, and `models`. Choose **Run and Debug → Run orbit pair (MLP + diffusion)** and press **F5**. The launch configuration uses the project's Python interpreter. The trained MLP is already supplied.

Or paste this one command into the VS Code PowerShell terminal from that folder:

~~~powershell
.\.venv\Scripts\python.exe .\run_orbit_pair.py
~~~

The default example plots southern L1 halo orbit 12 and southern L2 halo orbit 1. Each model predicts seven initial costates and a flight time for 50 equally spaced arrival phases, then the runner applies single shooting to one MLP guess and each individual diffusion draw for the first phase (0° departure, 0° arrival). Predictions always use the same 50-row batch. The terminal prints the exact output folder under `results/model_validation/orbit_pair_runs/`.

| Open this file | What to look for |
|---|---|
| `orbit_pair.png` | The two halo orbits, departure point, and selected arrival targets in the rotating frame. |
| `features.csv` | Boundary states, orbit parameters, and phase metadata passed to prediction. |
| `mlp_predictions.csv` | `predicted_costate_1` through `predicted_costate_7` and `predicted_time_of_flight` in normalized time units. |
| `shooting_check.csv` | One row per attempted transfer. `optimizer_converged=True` means the solver passed the shooting tolerance. `propagation_success=True` means the refined trajectory was replayed. Read `terminal_position_error_km` for the arrival miss; `error_message` records execution errors. |

### Change the example

~~~powershell
.\.venv\Scripts\python.exe .\run_orbit_pair.py --final-orbit 25 --initial-phase 29 --limit 5
~~~

This selects L2 orbit 25, departs L1 orbit 12 at 29°, and checks the first five arrival phases (0°, 7.2°, 14.4°, 21.6°, 28.8°). Use `--limit 50` to check every phase or `--help` to list options. Every run gets a new folder.

## Source folders

- `src/dynamics/` contains rotating-frame dynamics, orbit catalog access, propagation, and orbit plots.
- `src/transfers/` contains the single-shooting solver, transfer generation, and optimizer validation.
- `src/machine_learning/` contains dataset assembly, MLP and diffusion training, and prediction.

See the [Python orbital workflow guide](src/README.md) for scripts and runnable examples.

## 2. Configure features

Edit `config.py` only. Feature groups can be switched on/off:

```python
FEATURE_GROUPS = {
    "phases": False,
    "orbit_parameters": True,
    "boundary_states": False,  # example ablation
    "engine_parameters": False,
}
```

Remove individual features with `EXCLUDE_FEATURES`, or edit the lists in `FEATURES`.
For phases, choose `PHASE_ENCODING = "sin_cos"` or `"raw"`.
Training saves the feature list and phase-angle units in the model checkpoint. Prediction uses that checkpoint to prepare inputs, including phase features, even if the training configuration changes.

Training targets are configurable in `TARGET_COLUMNS`. Verification requires predictions for all seven costates and `time_of_flight`.

## 3. Run

From the project root, train the MLP directly on the bundled
`data/raw/all_transfers_combined.csv`. To use another training CSV, set `DATA_PATH`
in `config.py`.

~~~powershell
.\.venv\Scripts\python.exe src/machine_learning/train_mlp.py
~~~

With the default configuration, training writes to the following paths. Rerunning
training replaces the files at these paths, including the checkpoint used by the
orbit-pair runner. For a separate experiment, change the output paths in
`config.py` first.

| Output | Contents |
| --- | --- |
| `models/mlp_costates_tof_16features_states.joblib` | Model, scalers, and feature and target metadata |
| `models/metrics_16features_states.csv` | Validation and test MAE, RMSE, and R² by target |
| `data/predictions/test_predictions_16features_states.csv` | Held-out predictions with transfer identifiers and boundary states |
| `data/processed/split_indices_16features_states.csv` | Train, validation, and test row indices |

To generate predictions for the 50 bundled candidate transfers, run:

~~~powershell
.\.venv\Scripts\python.exe src/machine_learning/predict_transfers.py data/raw/features_50phase_EML1S_12_EML2S_1_IP000.csv
~~~

This writes `data/predictions/candidate_predictions.csv`. For your own transfers,
supply a CSV with the inputs required by your checkpoint. For a phase-based
model, provide the saved sine/cosine features or the raw phase angles in the
model's training units (degrees for the bundled models). The generator's
`initial_phase_deg` and `final_phase_deg` columns are also accepted. Include the
boundary states and engine settings described below to verify the predictions.

## 4. Verify predictions in Python

Run a three-row smoke test from the project root with the included SciPy shooting solver.

~~~powershell
.\.venv\Scripts\python.exe src/model_validation/ml_output_validation.py --limit 3
~~~

By default the verifier reads the prediction CSV configured in `config.py`. To verify
the candidate transfers from step 3, add `--input data/predictions/candidate_predictions.csv`.
Omit `--limit` to check all rows.

Each row needs the normalized departure and arrival states (`X0_1` through `X0_6`
and `Xf_1` through `Xf_6`), engine settings (`c_n` and `T_n`), seven predicted
costates (`predicted_costate_1` through `predicted_costate_7`), and
`predicted_time_of_flight`. Keep the state and engine columns even when the model
uses only phase or orbit features.

The solver refines each guess and replays accepted solutions. Open
`results/model_validation/ml_output_validation.csv` for convergence, trial iterations,
refined costates, and flight time. A verified transfer has a replay residual norm below `1e-6`.

## 5. Recommended experiments

- A: phases + orbit parameters
- B: phases + boundary states
- C: phases + orbit parameters + boundary states
- D: all groups

Use the same split seed and report metrics plus optimizer convergence and iteration
count. For a stronger generalization test, use phase/orbit-grouped holdouts rather
than only a random row split.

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
