"""Anonymized code supplement. Run this file to print the README text."""

README = r"""
# Anonymous method code excerpt

This repository contains a concise, anonymized implementation of the central
source-calibrated input repair and frozen output-correction components.

It is a code excerpt for review, not a complete end-to-end reproduction:
dataset readers, pretrained backbones, fitted checkpoints, source data,
training utilities, and experiment outputs are intentionally omitted. The
caller supplies a frozen predictor, learned checkpoints, operating-condition
features, and source-fitted statistics.

## Contents

- source_reference.py: weighted clean-source regression and threshold helpers.
- streaming_repair.py: bounded repair with persistence, overlap deduplication,
  and reset behavior.
- relation_encoder.py: learned relation-neighbor feature encoder.
- output_correction.py: source-normalized evidence and bounded residual
  inference.
- evaluation.py: task-unit aggregation and paired T/C/G decomposition.
- tests/test_core.py: synthetic unit tests; no study data are included.
- setup.py and requirements.py: minimal installation metadata.
- package_release.py: build a Python-only source archive.

## Local checks

    python -m unittest discover -s tests -v
    python package_release.py --output /path/outside/this/directory/source.zip

The code targets Python 3.10+ and requires NumPy, pandas, and PyTorch. No
pretrained model or dataset is bundled.

## Evaluation contract

The frozen predictor and correction heads do not update during deployment.
Source normalization and repair bands are fixed before deployment. The input
repair component consumes chronological physical observations and observed
operating conditions only. It does not consume task labels, event boundaries,
or perturbation metadata.

The output path adds a linear residual and a nonlinear residual clipped to a
source-calibrated bound, then applies any task-specific output projection.

For engine-window MAE, errors are averaged over windows within engine. For
record-level wear, window predictions are averaged within record before
absolute error is computed. The paired decomposition is T = C + G, where T is
total shifted improvement, C is matched-clean improvement, and G is the change
in perturbation-induced error.

This excerpt does not include training code or claim independent confirmation.
A complete, reproducible release can accompany the final publication version.
"""


if __name__ == "__main__":
    print(README)
