"""Synthetic checks for the anonymized algorithm excerpt."""

import unittest

import numpy as np
import pandas as pd
import torch

from frozen_correction.evaluation import aggregate_units, gain_decomposition
from frozen_correction.output_correction import apply_correction, build_evidence
from frozen_correction.source_reference import ChannelReference, weighted_quantile
from frozen_correction.streaming_repair import StreamingRepair


class CoreTests(unittest.TestCase):
    def test_weighted_quantile(self):
        got = weighted_quantile(
            np.array([1.0, 3.0, 2.0]), np.array([0.2, 0.6, 0.2]), 0.7
        )
        self.assertEqual(got, 3.0)

    def test_overlap_is_reused_and_gap_resets_history(self):
        reference = ChannelReference(
            beta=np.array([[0.0]]),
            intercept=np.array([0.0]),
            selected=np.array([True]),
            point_band=np.array([1.0]),
            persistent_band=np.array([1.0]),
            correction_cap=np.array([2.0]),
        )
        repair = StreamingRepair(reference, n_conditions=0, run_length=3)
        first = np.full((3, 1), 5.0, dtype=np.float32)
        conditions = np.empty((3, 0), dtype=np.float32)
        issued_a = repair.process(first, conditions, np.arange(3), "stream-A")
        overlap = np.full((3, 1), 5.0, dtype=np.float32)
        issued_b = repair.process(overlap, conditions, np.arange(2, 5), "stream-A")
        self.assertEqual(float(issued_a[-1, 0]), float(issued_b[0, 0]))
        after_gap = repair.process(
            np.full((1, 1), 5.0, dtype=np.float32),
            np.empty((1, 0), dtype=np.float32),
            np.array([20]),
            "stream-A",
        )
        self.assertEqual(float(after_gap[0, 0]), 3.0)

    def test_output_components_are_bounded_and_projected_after_sum(self):
        evidence = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        base = torch.tensor([0.8, 0.1])
        beta = torch.tensor([0.1, 0.0])

        def nonlinear(x):
            return torch.tensor([0.5, -0.5], dtype=x.dtype)

        result = apply_correction(
            base,
            evidence,
            beta,
            nonlinear,
            nonlinear_bound=0.2,
            physical_scale=10.0,
            output_bounds=(0.0, 1.0),
        )
        np.testing.assert_allclose(result["prediction"].numpy(), [10.0, 2.0])
        np.testing.assert_allclose(result["nonlinear_delta"].numpy(), [2.0, -2.0])

    def test_evidence_uses_source_normalized_features(self):
        h = np.array([[1.0, 2.0]])
        x = np.array([[5.0, 9.0]])
        z = build_evidence(
            h, x, np.array([1.0, 1.0]), np.array([2.0, 4.0])
        )
        np.testing.assert_allclose(z, [[1.0, 2.0, 2.0, 2.0]])

    def test_record_metric_averages_prediction_before_absolute_error(self):
        windows = pd.DataFrame(
            {"unit_id": ["r1", "r1"], "cluster_id": ["g1", "g1"], "truth": [0, 0]}
        )
        errors = aggregate_units(
            windows,
            np.array([1.0, -1.0]),
            "mean_prediction_then_absolute_error",
        )
        self.assertEqual(float(errors.iloc[0, -1]), 0.0)

    def test_gain_decomposition_is_paired(self):
        gains = gain_decomposition(
            np.array([4.0, 3.0]),
            np.array([2.0, 4.0]),
            np.array([2.0, 1.0]),
            np.array([1.0, 2.0]),
        )
        np.testing.assert_allclose(gains["T"], gains["C"] + gains["G"])

    def test_source_reference_uses_disjoint_complete_groups(self):
        from frozen_correction.source_reference import fit_cross_channel_reference

        rng = np.random.default_rng(7)
        groups = {}
        for i in range(5):
            condition = rng.normal(size=(40, 1))
            first = condition[:, 0] + rng.normal(scale=0.2, size=40)
            second = 1.8 * first + 0.2 * condition[:, 0] + rng.normal(
                scale=0.1, size=40
            )
            sensors = np.column_stack([first, second])
            groups[str(i)] = (sensors, condition, np.full(40, 1 / 40))
        reference, diagnostics = fit_cross_channel_reference(
            groups,
            fit_groups=["0", "1", "2"],
            calibration_groups=["3", "4"],
            percentile=0.85,
            run_length=5,
        )
        self.assertEqual(reference.beta.shape, (3, 2))
        self.assertEqual(reference.point_band.shape, (2,))
        self.assertTrue(np.isfinite(diagnostics["cross_leave_group_out_mae"]).all())

    def test_relation_encoder_shapes_and_neighbor_exclusion(self):
        from frozen_correction.relation_encoder import RelationEncoder

        model = RelationEncoder(2, 4, 3, n_neighbors=2, output_size=8).eval()
        embedding, indices = model(torch.randn(5, 2, 4, 3))
        self.assertEqual(tuple(embedding.shape), (5, 8))
        self.assertEqual(tuple(indices.shape), (5, 4, 3))
        for node in range(4):
            self.assertTrue(torch.all(indices[:, node, 0] == node))


if __name__ == "__main__":
    unittest.main()
