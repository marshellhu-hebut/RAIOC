"""Small, dataset-independent configuration and shape contracts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CoreConfig:
    """Parameters frozen by the evaluated configuration."""

    repair_percentile: float = 0.85
    persistent_length: int = 5
    relation_neighbors: int = 5
    nonlinear_bound_percentile: float = 0.80

    def __post_init__(self) -> None:
        if not 0.0 <= self.repair_percentile <= 1.0:
            raise ValueError("repair_percentile must be in [0, 1]")
        if self.persistent_length < 1:
            raise ValueError("persistent_length must be positive")
        if self.relation_neighbors < 1:
            raise ValueError("relation_neighbors must be positive")
        if not 0.0 <= self.nonlinear_bound_percentile <= 1.0:
            raise ValueError("nonlinear_bound_percentile must be in [0, 1]")


DEFAULT_CONFIG = CoreConfig()
