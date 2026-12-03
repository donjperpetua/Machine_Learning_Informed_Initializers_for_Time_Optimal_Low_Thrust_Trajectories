"""Shared feature engineering and validation helpers."""
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import config


def selected_feature_columns():
    cols = []
    for group, enabled in config.FEATURE_GROUPS.items():
        if not enabled:
            continue
        spec = config.FEATURES[group]
        if group == "boundary_states":
            cols.extend(spec.get("initial", []))
            cols.extend(spec.get("final", []))
        else:
            cols.extend(spec)
    cols = [c for c in cols if c not in config.EXCLUDE_FEATURES]

    if "phases" in config.FEATURES and config.FEATURE_GROUPS.get("phases", False):
        phase_cols = config.FEATURES["phases"]
        if config.PHASE_ENCODING == "sin_cos":
            encoded = []
            for col in phase_cols:
                encoded.extend([f"{col}_sin", f"{col}_cos"])
            cols = [c for c in cols if c not in phase_cols]
            # Preserve the location of phase features at the front.
            cols = encoded + cols
        elif config.PHASE_ENCODING != "raw":
            raise ValueError("PHASE_ENCODING must be 'raw' or 'sin_cos'.")
    return cols


def engineer_features(df):
    df = df.copy()
    # Orbit catalog exports use component names; the training rows use indices.
    for prefix in ("X0", "Xf"):
        for i, component in enumerate(("x", "y", "z", "vx", "vy", "vz"), 1):
            source, target = f"{prefix}_{component}", f"{prefix}_{i}"
            if target not in df and source in df:
                df[target] = df[source]
    for phase in ("initial_phase", "final_phase"):
        if phase not in df and phase + "_deg" in df:
            df[phase] = df[phase + "_deg"]
    if config.FEATURE_GROUPS.get("phases", False) and config.PHASE_ENCODING == "sin_cos":
        for col in config.FEATURES["phases"]:
            if col not in df:
                raise KeyError(f"Missing phase column required for encoding: {col}")
            angle = np.deg2rad(df[col]) if config.PHASE_IN_DEGREES else df[col]
            df[f"{col}_sin"] = np.sin(angle)
            df[f"{col}_cos"] = np.cos(angle)
    return df


def validate_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing {label} columns in source data: {missing}")


def finite_mask(df, columns):
    arr = df[columns].to_numpy(dtype=float)
    return np.isfinite(arr).all(axis=1)
