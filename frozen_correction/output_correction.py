"""Frozen linear-plus-bounded-nonlinear output correction."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import nn


def build_evidence(
    relation_embedding: np.ndarray,
    source_features: np.ndarray,
    source_mean: np.ndarray,
    source_scale: np.ndarray,
) -> np.ndarray:
    """Concatenate relation features with source-normalized current features."""
    relation_embedding = np.asarray(relation_embedding, dtype=np.float32)
    source_features = np.asarray(source_features, dtype=np.float32)
    source_mean = np.asarray(source_mean, dtype=np.float32)
    source_scale = np.asarray(source_scale, dtype=np.float32)
    if relation_embedding.ndim != 2 or source_features.ndim != 2:
        raise ValueError("embeddings and features must be matrices")
    if len(relation_embedding) != len(source_features):
        raise ValueError("embedding and feature batches must agree")
    if source_mean.shape != (source_features.shape[1],):
        raise ValueError("source_mean has the wrong shape")
    if source_scale.shape != source_mean.shape or np.any(source_scale <= 0):
        raise ValueError("source_scale must be positive and match source_mean")
    normalized = (source_features - source_mean) / source_scale
    evidence = np.concatenate([relation_embedding, normalized], axis=1)
    if not np.isfinite(evidence).all():
        raise ValueError("correction evidence must be finite")
    return evidence


class NonlinearResidual(nn.Module):
    """Nonlinear residual head with a frozen source-learned context vector."""

    def __init__(
        self,
        input_size: int,
        context_embedding: torch.Tensor,
        width: int = 64,
    ) -> None:
        super().__init__()
        context_embedding = torch.as_tensor(context_embedding, dtype=torch.float32)
        if context_embedding.ndim != 1:
            raise ValueError("context_embedding must be a vector")
        self.register_buffer("context_embedding", context_embedding.clone())
        self.network = nn.Sequential(
            nn.Linear(input_size + len(context_embedding), width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        context = self.context_embedding.expand(len(evidence), -1)
        return self.network(torch.cat([evidence, context], dim=1)).flatten()


@torch.inference_mode()
def apply_correction(
    original_prediction: torch.Tensor,
    evidence: torch.Tensor,
    linear_coefficients: torch.Tensor,
    nonlinear_head: Callable[[torch.Tensor], torch.Tensor],
    nonlinear_bound: float,
    physical_scale: float,
    output_bounds: tuple[float, float] | None,
) -> dict[str, torch.Tensor]:
    """Issue a frozen correction and return its components in physical units.

    Both correction terms are added in the predictor's normalized target
    coordinate. Optional output projection is applied after their sum.
    """
    if original_prediction.ndim != 1 or evidence.ndim != 2:
        raise ValueError("expected a vector of predictions and a feature matrix")
    if len(original_prediction) != len(evidence):
        raise ValueError("prediction and evidence batch sizes differ")
    if linear_coefficients.shape != (evidence.shape[1],):
        raise ValueError("linear coefficient dimension does not match evidence")
    if nonlinear_bound < 0 or physical_scale <= 0:
        raise ValueError("invalid output scale or nonlinear bound")

    linear = evidence @ linear_coefficients
    nonlinear_raw = nonlinear_head(evidence)
    if nonlinear_raw.shape != original_prediction.shape:
        raise ValueError("nonlinear head must return one scalar per example")
    if not torch.isfinite(nonlinear_raw).all():
        raise ValueError("nonlinear head returned a nonfinite value")
    nonlinear = nonlinear_raw.clamp(-nonlinear_bound, nonlinear_bound)
    corrected = original_prediction + linear + nonlinear
    if output_bounds is not None:
        lower, upper = output_bounds
        if not lower < upper:
            raise ValueError("output bounds must be increasing")
        corrected = corrected.clamp(lower, upper)

    scale = float(physical_scale)
    return {
        "prediction": corrected * scale,
        "linear_delta": linear * scale,
        "nonlinear_delta": nonlinear * scale,
        "nonlinear_raw": nonlinear_raw * scale,
    }
