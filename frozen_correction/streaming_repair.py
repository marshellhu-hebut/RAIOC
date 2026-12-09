"""Bounded causal repair with physical-position deduplication and reset rules."""

from __future__ import annotations

from collections import deque

import numpy as np

from .source_reference import ChannelReference


class StreamingRepair:
    """Apply source-fitted repair bands to chronological sensor observations.

    Repeated physical positions from overlapping windows reuse the cached issued
    value. Gaps and stream changes reset persistence history. The caller supplies
    observed operating conditions only.
    """

    def __init__(
        self,
        reference: ChannelReference,
        n_conditions: int,
        run_length: int = 5,
        cache_size: int = 100_000,
    ) -> None:
        if run_length < 1 or cache_size < 1:
            raise ValueError("run_length and cache_size must be positive")
        self.reference = reference
        self.n_conditions = int(n_conditions)
        self.run_length = int(run_length)
        self.cache_size = int(cache_size)
        n_sensors = len(reference.selected)
        reference.validate(n_sensors, n_conditions)
        self.reset()

    def reset(self) -> None:
        """Reset state at a new independent stream."""
        self._stream = None
        self._last_position = None
        self._residual_history: deque[np.ndarray] = deque(maxlen=self.run_length)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._age = 0
        self._last_valid = False

    def _repair_one(self, sensors: np.ndarray, conditions: np.ndarray) -> np.ndarray:
        ref = self.reference
        row = np.concatenate([sensors, conditions]).astype(np.float64, copy=False)
        prediction = row @ ref.beta + ref.intercept
        residual = sensors.astype(np.float64) - prediction
        valid = np.isfinite(row).all() and np.isfinite(prediction).all()
        repaired = sensors.astype(np.float32, copy=True)
        if not valid:
            self._residual_history.clear()
            self._age = 0
            self._last_valid = False
            return repaired

        point_change = np.zeros(len(sensors), dtype=bool)
        for j in np.flatnonzero(ref.selected):
            delta = min(max(abs(residual[j]) - ref.point_band[j], 0.0),
                        ref.correction_cap[j])
            if delta > 0:
                repaired[j] = np.float32(
                    sensors[j] - np.sign(residual[j]) * delta
                )
                point_change[j] = True

        self._residual_history.append(residual.copy())
        self._age = self._age + 1 if self._last_valid else 1
        self._last_valid = True
        if self._age >= self.run_length and len(self._residual_history) == self.run_length:
            history = np.stack(self._residual_history)
            for j in np.flatnonzero(ref.selected & ~point_change):
                mean_residual = float(history[:, j].mean())
                if residual[j] == 0 or residual[j] * mean_residual <= 0:
                    continue
                excess = abs(mean_residual) - ref.persistent_band[j]
                if excess <= 0:
                    continue
                delta = min(abs(residual[j]), excess, ref.correction_cap[j])
                repaired[j] = np.float32(
                    sensors[j] - np.sign(residual[j]) * delta
                )
        return repaired

    def process(
        self,
        sensors: np.ndarray,
        conditions: np.ndarray,
        positions: np.ndarray,
        stream_id: str,
    ) -> np.ndarray:
        """Return repaired samples aligned to the supplied physical positions."""
        sensors = np.asarray(sensors, dtype=np.float32)
        conditions = np.asarray(conditions, dtype=np.float32)
        positions = np.asarray(positions, dtype=np.int64)
        if sensors.ndim != 2 or sensors.shape[1] != len(self.reference.selected):
            raise ValueError("sensors must have shape [points, channels]")
        if conditions.shape != (len(sensors), self.n_conditions):
            raise ValueError("conditions must align with sensor observations")
        if positions.shape != (len(sensors),) or not len(positions):
            raise ValueError("positions must contain one integer per observation")
        if np.any(np.diff(positions) <= 0):
            raise ValueError("positions must be strictly increasing within a window")

        stream_id = str(stream_id)
        if stream_id != self._stream:
            self.reset()
            self._stream = stream_id
        if self._last_position is not None and positions[0] > self._last_position + 1:
            self.reset()
            self._stream = stream_id

        result = np.empty_like(sensors)
        for i, position in enumerate(positions):
            pos = int(position)
            if pos in self._cache:
                raw_old, cond_old, repaired_old = self._cache[pos]
                if not np.array_equal(raw_old, sensors[i], equal_nan=True):
                    raise ValueError("overlapping windows disagree on sensor values")
                if not np.array_equal(cond_old, conditions[i], equal_nan=True):
                    raise ValueError("overlapping windows disagree on conditions")
                result[i] = repaired_old
                continue
            if self._last_position is not None and pos <= self._last_position:
                raise ValueError("position history expired; replay the stream prefix")
            if self._last_position is not None and pos != self._last_position + 1:
                self._residual_history.clear()
                self._age = 0
                self._last_valid = False
            repaired = self._repair_one(sensors[i], conditions[i])
            self._cache[pos] = (sensors[i].copy(), conditions[i].copy(), repaired.copy())
            self._last_position = pos
            result[i] = repaired

        cutoff = (self._last_position or 0) - self.cache_size
        for old_position in tuple(self._cache):
            if old_position < cutoff:
                del self._cache[old_position]
        return result
