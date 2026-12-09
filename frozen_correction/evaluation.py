"""Task-unit aggregation and paired correction-gain decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_units(
    windows: pd.DataFrame,
    predictions: np.ndarray,
    task_kind: str,
) -> pd.DataFrame:
    """Aggregate windows according to the task's declared evaluation unit.

    For engine-window MAE, compute absolute error per window then average within
    engine. For record wear, average issued predictions within record before
    computing record absolute error.
    """
    required = {"unit_id", "cluster_id", "truth"}
    if not required.issubset(windows.columns):
        raise ValueError(f"windows must contain {sorted(required)}")
    predictions = np.asarray(predictions, dtype=np.float64)
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    if predictions.ndim != 2 or len(predictions) != len(windows):
        raise ValueError("predictions must align with window metadata")
    if not np.isfinite(predictions).all():
        raise ValueError("predictions must be finite")

    frame = windows[["unit_id", "cluster_id", "truth"]].copy().reset_index(drop=True)
    frame["unit_id"] = frame.unit_id.astype(str)
    frame["cluster_id"] = frame.cluster_id.astype(str)
    if (frame.groupby("unit_id").cluster_id.nunique() > 1).any():
        raise ValueError("a task unit cannot cross physical clusters")
    for j in range(predictions.shape[1]):
        frame[f"pred_{j}"] = predictions[:, j]
    group = frame.groupby(["unit_id", "cluster_id"], sort=False)

    if task_kind == "mean_prediction_then_absolute_error":
        issued = group[[f"pred_{j}" for j in range(predictions.shape[1])] + ["truth"]].mean()
        errors = issued.filter(regex=r"^pred_").sub(issued.truth, axis=0).abs()
    elif task_kind == "mean_window_absolute_error":
        errors = frame.filter(regex=r"^pred_").sub(frame.truth, axis=0).abs()
        errors = errors.groupby([frame.unit_id, frame.cluster_id], sort=False).mean()
    else:
        raise ValueError("unknown task_kind")
    return errors.add_prefix("ae_").reset_index()


def gain_decomposition(
    shifted_baseline: np.ndarray,
    shifted_candidate: np.ndarray,
    matched_clean_baseline: np.ndarray,
    matched_clean_candidate: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute paired T, C, G from aligned unit-level absolute errors."""
    arrays = [
        np.asarray(v, dtype=np.float64)
        for v in (
            shifted_baseline,
            shifted_candidate,
            matched_clean_baseline,
            matched_clean_candidate,
        )
    ]
    if any(v.shape != arrays[0].shape for v in arrays):
        raise ValueError("all paired unit arrays must have identical shapes")
    if any(not np.isfinite(v).all() for v in arrays):
        raise ValueError("paired errors must be finite")
    shifted_base, shifted_candidate, clean_base, clean_candidate = arrays
    total = shifted_base - shifted_candidate
    clean = clean_base - clean_candidate
    extra = (shifted_base - clean_base) - (shifted_candidate - clean_candidate)
    if not np.allclose(total, clean + extra, atol=2e-14, rtol=0):
        raise ArithmeticError("paired gain identity T = C + G failed")
    return {"T": total, "C": clean, "G": extra}
