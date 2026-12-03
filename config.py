
"""
Central configuration for CR3BP transfer costate/time-of-flight regression.

Experiment:
- Initial/final Jacobi constants
- Initial/final orbit amplitudes
- Initial/departure phase (sin/cos encoded)

Total input features: 6
Targets: 7 costates + time of flight
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "all_transfers_combined.csv"
MODEL_DIR = PROJECT_ROOT / "models"
PREDICTION_DIR = PROJECT_ROOT / "data" / "predictions"
RESULTS_DIR = PROJECT_ROOT / "data" / "optimizer_results"

# --------------------------- Feature selection ---------------------------


FEATURE_GROUPS = {
    "phases": False,
    "orbit_parameters": True,
    "boundary_states": True,
    "engine_parameters": False,
}

FEATURES = {
    "phases": ["initial_phase", "final_phase"],
    "orbit_parameters": [
        "initial_jacobi",
        "final_jacobi",
        "initial_Az",
        "final_Az",
    ],
    "boundary_states": {
        "initial": [f"X0_{i}" for i in range(1, 7)],
        "final": [f"Xf_{i}" for i in range(1, 7)],
    },
    "engine_parameters": ["c_n", "T_n"],
}

EXCLUDE_FEATURES = []

PHASE_ENCODING = "sin_cos"
PHASE_IN_DEGREES = True


# ------------------------------ Targets ----------------------------------

TARGET_COLUMNS = [
    f"costate_{i}" for i in range(1, 8)
] + ["time_of_flight"]

# ------------------------------- Training -------------------------------

MODEL_TYPE = "mlp"

HIDDEN_LAYER_SIZES = (128, 64, 32)
ACTIVATION = "relu"
ALPHA = 1e-3
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_ITER = 500
EARLY_STOPPING = False
RANDOM_STATE = 42

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

# ------------------------- Dataset filtering -----------------------------

FILTER_CONVERGED_ONLY = True
CONVERGED_COLUMN = "converged"
CONVERGED_VALUE = 1

# ------------------------------- Outputs --------------------------------
# Unique names for this experiment; original results remain untouched.


MODEL_PATH = MODEL_DIR / "mlp_costates_tof_16features_states.joblib"

PREPARED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "prepared_dataset_16features_states.csv"
)

SPLIT_INDEX_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "split_indices_16features_states.csv"
)

PREDICTION_PATH = (
    PREDICTION_DIR / "test_predictions_16features_states.csv"
)

METRICS_PATH = MODEL_DIR / "metrics_16features_states.csv"


# ------------------------- MATLAB verification --------------------------

MATLAB_FUNCTION = "run_transfer_from_ml_guess"
