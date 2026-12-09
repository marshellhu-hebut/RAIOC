"""Anonymized core components for frozen multichannel correction."""

from .config import CoreConfig, DEFAULT_CONFIG
from .output_correction import apply_correction, build_evidence
from .streaming_repair import StreamingRepair

__all__ = [
    "CoreConfig",
    "DEFAULT_CONFIG",
    "StreamingRepair",
    "apply_correction",
    "build_evidence",
]
