"""Clean-source channel references and weighted threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Left-inverse weighted empirical quantile with stable tie handling."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or weights.shape != values.shape:
        raise ValueError("values and weights must be aligned one-dimensional arrays")
    if not 0.0 <= q <= 1.0 or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("invalid quantile or weights")

    keep = (weights > 0) & np.isfinite(values)
    if not keep.any():
        raise ValueError("no finite values with positive weight")
    values, weights = values[keep], weights[keep]
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = np.searchsorted(cumulative, q * cumulative[-1], side="left")
    return float(values[order[min(index, len(order) - 1)]])


@dataclass(frozen=True)
class ChannelReference:
    """Source-fitted regression and clean-source repair bands."""

    beta: np.ndarray
    intercept: np.ndarray
    selected: np.ndarray
    point_band: np.ndarray
    persistent_band: np.ndarray
    correction_cap: np.ndarray

    def validate(self, n_sensors: int, n_conditions: int) -> None:
        shape = (n_sensors + n_conditions, n_sensors)
        if self.beta.shape != shape:
            raise ValueError(f"beta must have shape {shape}")
        for name, value in (
            ("intercept", self.intercept),
            ("selected", self.selected),
            ("point_band", self.point_band),
            ("persistent_band", self.persistent_band),
            ("correction_cap", self.correction_cap),
        ):
            if value.shape != (n_sensors,):
                raise ValueError(f"{name} must have shape {(n_sensors,)}")
        if not np.isfinite(self.beta).all() or not np.isfinite(self.intercept).all():
            raise ValueError("reference parameters must be finite")
        for value in (self.point_band, self.persistent_band, self.correction_cap):
            if np.any(value[self.selected] < 0) or not np.isfinite(value[self.selected]).all():
                raise ValueError("selected-channel bands and caps must be finite and nonnegative")


def fit_weighted_ridge(
    design: np.ndarray,
    sensors: np.ndarray,
    weights: np.ndarray,
    ridge: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit all sensor references with one weighted ridge regression.

    Design columns contain observed sensors followed by operating conditions.
    Inputs must come from an allowed clean source-fit role.
    """
    design = np.asarray(design, dtype=np.float64)
    sensors = np.asarray(sensors, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if design.ndim != 2 or sensors.ndim != 2 or len(design) != len(sensors):
        raise ValueError("design and sensors must be aligned matrices")
    if weights.shape != (len(design),) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("invalid sample weights")
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError("ridge must be positive and finite")
    if not np.isfinite(design).all() or not np.isfinite(sensors).all():
        raise ValueError("source-fit arrays must be finite")

    weights = weights / weights.sum()
    x_mean = weights @ design
    y_mean = weights @ sensors
    centered_x = design - x_mean
    centered_y = sensors - y_mean
    covariance = centered_x.T @ (weights[:, None] * centered_x)
    cross_covariance = centered_x.T @ (weights[:, None] * centered_y)
    beta = np.linalg.solve(
        covariance + ridge * np.eye(design.shape[1]), cross_covariance
    )
    intercept = y_mean - x_mean @ beta
    return beta, intercept


def fit_cross_channel_reference(
    groups: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    fit_groups: Sequence[str],
    calibration_groups: Sequence[str],
    percentile: float = 0.85,
    ridge: float = 0.01,
    run_length: int = 5,
) -> tuple[ChannelReference, dict[str, np.ndarray]]:
    """Select cross-channel references and calibrate them on clean source groups.

    Each group maps to sensor values, observed conditions, and position weights.
    Channel screening holds out a complete physical group. The baseline uses
    conditions only; the candidate uses other sensor channels and conditions.
    Thresholds and caps use disjoint calibration and fit groups respectively.
    """
    fit_groups = tuple(map(str, fit_groups))
    calibration_groups = tuple(map(str, calibration_groups))
    if not fit_groups or not calibration_groups:
        raise ValueError("fit and calibration groups must be nonempty")
    if set(fit_groups) & set(calibration_groups):
        raise ValueError("fit and calibration groups must be disjoint")
    if not 0 <= percentile <= 1 or run_length < 1:
        raise ValueError("invalid calibration parameters")

    first_sensors, first_conditions, _ = groups[fit_groups[0]]
    n_sensors = np.asarray(first_sensors).shape[1]
    n_conditions = np.asarray(first_conditions).shape[1]

    def pool(names: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, cs, ws = [], [], []
        for name in names:
            if name not in groups:
                raise KeyError(f"missing source group: {name}")
            x, c, w = groups[name]
            x = np.asarray(x, dtype=np.float64)
            c = np.asarray(c, dtype=np.float64)
            w = np.asarray(w, dtype=np.float64)
            if x.ndim != 2 or x.shape[1] != n_sensors:
                raise ValueError("sensor channel counts must be consistent")
            if c.shape != (len(x), n_conditions) or w.shape != (len(x),):
                raise ValueError("conditions and weights must align with sensors")
            if not np.isfinite(x).all() or not np.isfinite(c).all():
                raise ValueError("source groups must be finite")
            if np.any(w < 0) or not np.isclose(w.sum(), 1.0):
                raise ValueError("within-group weights must sum to one")
            xs.append(x)
            cs.append(c)
            ws.append(w / len(names))
        return np.concatenate(xs), np.concatenate(cs), np.concatenate(ws)

    x_fit, c_fit, w_fit = pool(fit_groups)
    beta = np.zeros((n_sensors + n_conditions, n_sensors), dtype=np.float64)
    intercept = np.zeros(n_sensors, dtype=np.float64)
    selected = np.zeros(n_sensors, dtype=bool)
    baseline_error = np.zeros(n_sensors, dtype=np.float64)
    cross_error = np.zeros(n_sensors, dtype=np.float64)

    for target in range(n_sensors):
        other = [j for j in range(n_sensors) if j != target]
        columns = other + list(range(n_sensors, n_sensors + n_conditions))
        group_baseline, group_cross = [], []
        for held in fit_groups:
            training_groups = [name for name in fit_groups if name != held]
            if not training_groups:
                continue
            xt, ct, wt = pool(training_groups)
            xv, cv, wv = pool([held])
            y_train = xt[:, [target]]
            y_valid = xv[:, target]
            x_cross = np.column_stack([xt[:, other], ct])
            v_cross = np.column_stack([xv[:, other], cv])
            b0, i0 = fit_weighted_ridge(ct, y_train, wt, ridge)
            b1, i1 = fit_weighted_ridge(x_cross, y_train, wt, ridge)
            group_baseline.append(float(wv @ abs((cv @ b0[:, 0] + i0[0]) - y_valid)))
            group_cross.append(float(wv @ abs((v_cross @ b1[:, 0] + i1[0]) - y_valid)))
        if not group_baseline:
            raise ValueError("channel selection requires at least two fit groups")
        baseline_error[target] = np.mean(group_baseline)
        cross_error[target] = np.mean(group_cross)
        selected[target] = cross_error[target] < baseline_error[target]

        x_cross_fit = np.column_stack([x_fit[:, other], c_fit])
        b, i = fit_weighted_ridge(x_cross_fit, x_fit[:, [target]], w_fit, ridge)
        beta[columns, target] = b[:, 0]
        intercept[target] = i[0]

    sensor_mean = w_fit @ x_fit
    sensor_var = w_fit @ ((x_fit - sensor_mean) ** 2)
    correction_cap = np.sqrt(np.maximum(sensor_var, 0.0))
    point_parts = [[] for _ in range(n_sensors)]
    point_weights = [[] for _ in range(n_sensors)]
    persist_parts = [[] for _ in range(n_sensors)]
    persist_weights = [[] for _ in range(n_sensors)]
    for name in calibration_groups:
        x, c, w = groups[name]
        x = np.asarray(x, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64) / len(calibration_groups)
        design = np.column_stack([x, c])
        residual = x - (design @ beta + intercept)
        valid = np.isfinite(residual).all(axis=1)
        for channel in np.flatnonzero(selected):
            point_parts[channel].append(np.abs(residual[:, channel]))
            point_weights[channel].append(w * valid)
            run_values, run_w = [], []
            for end in range(run_length - 1, len(x)):
                begin = end - run_length + 1
                if valid[begin : end + 1].all():
                    run_values.append(abs(residual[begin : end + 1, channel].mean()))
                    run_w.append(w[end])
            persist_parts[channel].append(np.asarray(run_values, dtype=np.float64))
            persist_weights[channel].append(np.asarray(run_w, dtype=np.float64))

    point_band = np.full(n_sensors, np.inf)
    persistent_band = np.full(n_sensors, np.inf)
    for channel in np.flatnonzero(selected):
        point_band[channel] = weighted_quantile(
            np.concatenate(point_parts[channel]),
            np.concatenate(point_weights[channel]),
            percentile,
        )
        persistent_band[channel] = weighted_quantile(
            np.concatenate(persist_parts[channel]),
            np.concatenate(persist_weights[channel]),
            percentile,
        )
    reference = ChannelReference(
        beta=beta,
        intercept=intercept,
        selected=selected,
        point_band=point_band,
        persistent_band=persistent_band,
        correction_cap=correction_cap,
    )
    reference.validate(n_sensors, n_conditions)
    return reference, {
        "baseline_leave_group_out_mae": baseline_error,
        "cross_leave_group_out_mae": cross_error,
    }


def calibrate_bands(
    residuals: np.ndarray,
    weights: np.ndarray,
    selected: np.ndarray,
    run_length: int,
    percentile: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate point and persistent-deviation bands from clean source data.

    Residual rows must be ordered unique physical samples. Calibrate each
    independent stream separately so a rolling history cannot cross boundaries.
    """
    residuals = np.asarray(residuals, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    selected = np.asarray(selected, dtype=bool)
    if residuals.ndim != 2 or weights.shape != (len(residuals),):
        raise ValueError("residuals and weights must be aligned")
    if selected.shape != (residuals.shape[1],):
        raise ValueError("channel selection has the wrong shape")
    if run_length < 1 or not 0 <= percentile <= 1:
        raise ValueError("invalid calibration parameters")

    point = np.full(residuals.shape[1], np.inf)
    persistent = np.full(residuals.shape[1], np.inf)
    for channel in np.flatnonzero(selected):
        point[channel] = weighted_quantile(
            np.abs(residuals[:, channel]), weights, percentile
        )
        run_mean = np.full(len(residuals), np.nan)
        for end in range(run_length - 1, len(residuals)):
            segment = residuals[end - run_length + 1 : end + 1, channel]
            if np.isfinite(segment).all():
                run_mean[end] = segment.mean()
        persistent[channel] = weighted_quantile(
            np.abs(run_mean), weights, percentile
        )
    return point, persistent


def pool_clean_groups(
    groups: Mapping[str, tuple[np.ndarray, np.ndarray]],
    names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Pool complete physical source groups with equal total group weight."""
    names = tuple(map(str, names))
    if not names or len(set(names)) != len(names):
        raise ValueError("group list must be nonempty and unique")
    arrays, pooled_weights = [], []
    for name in names:
        if name not in groups:
            raise KeyError(f"missing source group: {name}")
        design, weights = groups[name]
        design = np.asarray(design, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        if design.ndim != 2 or weights.shape != (len(design),):
            raise ValueError("invalid group arrays")
        if not np.isfinite(design).all() or not np.isclose(weights.sum(), 1.0):
            raise ValueError("each finite physical group must have unit total weight")
        arrays.append(design)
        pooled_weights.append(weights / len(names))
    return np.concatenate(arrays), np.concatenate(pooled_weights)
