# Python orbital workflow guide

Complete the [first-time setup](../README.md#1-first-time-setup), then run the PowerShell examples from the repository root (the folder containing `run_orbit_pair.py`). The scripts read the bundled orbit spreadsheets from `data/orbits/` and transfer archives from `data/transfers/phase_archives/`. Most outputs go to `results/orbital/`. Prediction verification writes to `results/model_validation/`. Run any script with `--help` to see its inputs and output options.

| Python script | Workflow |
| --- | --- |
| [generate_50phase_feature_dataset.py](dynamics/generate_50phase_feature_dataset.py) | Generate the 50-phase candidate CSV and MAT data for a selected orbit pair. |
| [orbit_gen.py](dynamics/orbit_gen.py) | Plot the southern L1/L2 halo families in 3D and in the XZ and XY planes, colored by Jacobi constant. |
| [traj_generation.py](transfers/traj_generation.py) | Generate a converged transfer grid using a central-difference continuation predictor and Levenberg-Marquardt shooting. Save records, metadata, convergence mask, guesses, and a trajectory plot. |
| [data_combine2csv.py](machine_learning/data_combine2csv.py) | Combine phase archives in numeric phase order with the pipeline's 34-column schema and one-based record indices. |
| [verify_data.py](dynamics/verify_data.py) | Replay stored solutions, plot their trajectories and halo orbits, and export terminal position and velocity errors. |
| [ml_output_validation.py](model_validation/ml_output_validation.py) | Refine model seeds, export optimizer and replay metrics, and plot residuals, iterations, terminal errors, and costate errors. |
| [animate_ml_seeded_transfers.py](transfers/animate_ml_seeded_transfers.py) | Select previously verified MLP candidates, refine and independently replay them, and animate verified paths. Supports manual transfer IDs and overlays of raw seeds. |
| [animate_shooting_sensitivity.py](dynamics/animate_shooting_sensitivity.py) | Perturb selected state or costate components of the embedded reference trajectory, propagate at fixed flight time, and animate separation from the reference. |

## Examples in PowerShell

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py src\dynamics\generate_50phase_feature_dataset.py
& $py src\machine_learning\data_combine2csv.py
& $py src\dynamics\verify_data.py --limit 5
& $py src\model_validation\ml_output_validation.py --limit 5
& $py src\transfers\animate_ml_seeded_transfers.py --count 3
& $py src\dynamics\animate_shooting_sensitivity.py --count 6
~~~

For trajectory generation, --phases sets arrival-phase resolution and --orbits limits the number of final orbits. --initial-phase sets departure phase in degrees. Start with a known solution via --initial-guess followed by seven costates and flight time, or use --seed to reproduce the random initialization. The original random first guess can fail to converge. Generated records must pass a positive-flight-time and shooting-residual check of 1e-6. A full grid can take considerable time. Run generation unattended or inspect its saved figure afterward.

SciPy DOP853 integrates the normalized CR3BP equations. Validation uses SciPy hybrid shooting, and generation uses Levenberg-Marquardt. SciPy solver status and hybrid trial-step counts are solver-specific. Length and time units are 389703 km and 382981 seconds. State vectors use x, y, z, vx, vy, vz, followed by mass and seven costates for controlled transfers.

The Python archive reader supports HDF5-backed v7.3 MAT files and older MAT structs. New MAT archives use the SciPy MAT v5 format with compression. The feature MAT file stores the dataset, feature and metadata columns as structures. The feature CSV preserves the reference dataset's column names and order.

The animation scripts export MP4 using the FFmpeg binary provided by imageio-ffmpeg. Use a .gif output filename for GIF or --show to open the animation interactively. Companion CSV files contain per-case measurements.

## Verification

The full archive conversion reproduced the original 28,351 rows and 34 columns, including row order, names, and numeric values within floating-point tolerance. The default 50-candidate table matched the reference export within 1.8e-10 maximum absolute numeric difference. Representative runs exercised two continuation targets and a generated MAT-to-CSV round trip, orbit plots, archive replay, optimizer verification, and both MP4 writers.
