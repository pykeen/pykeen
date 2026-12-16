"""Test the PyKEEN custom loss functions."""

import unittest
from collections.abc import Collection, Mapping
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
import unittest_templates
from torch.nn import functional

import pykeen.losses
from pykeen.losses import Loss, NSSALoss, apply_label_smoothing
from pykeen.pipeline import PipelineResult, pipeline
from tests import cases


class AdversarialBCELossTests(cases.SetwiseLossTestCase):
    """Unit test for adversarially weighted BCE."""

    cls = pykeen.losses.AdversarialBCEWithLogitsLoss


class CrossEntropyLossTests(cases.SetwiseLossTestCase):
    """Unit test for CrossEntropyLoss."""

    cls = pykeen.losses.CrossEntropyLoss


class BCEAfterSigmoidLossTests(cases.PointwiseLossTestCase):
    """Unit test for BCEAfterSigmoidLoss."""

    cls = pykeen.losses.BCEAfterSigmoidLoss


class DoubleMarginLossTests(cases.PointwiseLossTestCase):
    """Unit test for DoubleMarginLoss."""

    cls = pykeen.losses.DoubleMarginLoss


class FocalLossTests(cases.PointwiseLossTestCase):
    """Tests for focal loss."""

    cls = pykeen.losses.FocalLoss


class SoftplusLossTests(cases.PointwiseLossTestCase):
    """Unit test for SoftplusLoss."""

    cls = pykeen.losses.SoftplusLoss


class PointwiseHingeLossTests(cases.PointwiseLossTestCase):
    """Unit test for the pointwise hinge loss."""

    cls = pykeen.losses.PointwiseHingeLoss


class SoftPointwiseHingeLossTests(cases.PointwiseLossTestCase):
    """Unit test for the soft pointwise hinge loss."""

    cls = pykeen.losses.SoftPointwiseHingeLoss


class NSSALossTests(cases.SetwiseLossTestCase):
    """Unit test for NSSALoss."""

    cls = pykeen.losses.NSSALoss
    kwargs: ClassVar[Mapping[str, Any]] = {
        "margin": 1.0,
        "adversarial_temperature": 1.0,
    }


class NSSALossUniformWeightsTests(NSSALossTests):
    """Unit test for NSSALoss with uniform negative weights, i.e., ``adversarial_temperature=0``."""

    kwargs: ClassVar[Mapping[str, Any]] = {
        "margin": 1.0,
        "adversarial_temperature": 0.0,
    }


class AdversarialBCELossUniformWeightsTests(AdversarialBCELossTests):
    """Unit test for adversarial BCE with uniform negative weights, i.e., ``inverse_softmax_temperature=0``."""

    kwargs: ClassVar[Mapping[str, Any]] = {
        "inverse_softmax_temperature": 0.0,
    }


class TestCustomLossFunctions(unittest.TestCase):
    """Test the custom loss functions."""

    def test_pipeline(self):
        """Test the pipeline on RotatE with negative sampling self adversarial loss and nations."""
        loss = NSSALoss
        loss_kwargs = {"margin": 1.0, "adversarial_temperature": 1.0}
        pipeline_results = pipeline(
            model="RotatE",
            dataset="nations",
            loss=loss,
            loss_kwargs=loss_kwargs,
            training_kwargs={"use_tqdm": False},
        )
        assert isinstance(pipeline_results, PipelineResult)
        assert isinstance(pipeline_results.model.loss, loss)
        assert pipeline_results.model.loss.margin == 1.0
        assert pipeline_results.model.loss.inverse_softmax_temperature == 1.0


class BCEWithLogitsLossTestCase(cases.PointwiseLossTestCase):
    """Tests for binary cross entropy (stable) loss."""

    cls = pykeen.losses.BCEWithLogitsLoss


class MSELossTestCase(cases.PointwiseLossTestCase):
    """Tests for mean square error loss."""

    cls = pykeen.losses.MSELoss


class MarginRankingLossTestCase(cases.GMRLTestCase):
    """Tests for margin ranking loss."""

    cls = pykeen.losses.MarginRankingLoss


class SoftMarginrankingLossTestCase(cases.GMRLTestCase):
    """Tests for the soft margin ranking loss."""

    cls = pykeen.losses.SoftMarginRankingLoss


class MarginPairwiseLossTestCase(cases.GMRLTestCase):
    """Tests for general margin pairwise loss."""

    cls = pykeen.losses.MarginPairwiseLoss


class DeltaPointwiseLossTestCase(cases.PointwiseLossTestCase):
    """Tests for general delta point-wise loss."""

    cls = pykeen.losses.DeltaPointwiseLoss


class PairwiseLogisticLossTestCase(cases.GMRLTestCase):
    """Tests for the pairwise logistic loss."""

    cls = pykeen.losses.PairwiseLogisticLoss


class InfoNCELossTests(cases.SetwiseLossTestCase):
    """Unit test for InfoNCE loss."""

    cls = pykeen.losses.InfoNCELoss


class TestLosses(unittest_templates.MetaTestCase[Loss]):
    """Test that the loss functions all have tests."""

    base_cls = Loss
    base_test = cases.LossTestCase
    skip_cls: ClassVar[Collection[type]] = {
        # abstract classes
        pykeen.losses.PairwiseLoss,
        pykeen.losses.PointwiseLoss,
        pykeen.losses.SetwiseLoss,
        pykeen.losses.AdversarialLoss,
    }


class LabelSmoothingTest(unittest.TestCase):
    """Test label smoothing."""

    batch_size: int = 16
    num_entities: int = 32
    epsilon: float = 0.1
    relative_tolerance: float = 1.0e-4  # larger tolerance for float32

    def setUp(self) -> None:
        """Set up the test case with a fixed random seed."""
        self.random = np.random.RandomState(seed=42)

    def test_lcwa_label_smoothing(self):
        """Test if output is correct for the LCWA training loop use case."""
        # Create dummy dense labels
        labels = torch.zeros(self.batch_size, self.num_entities)
        for i in range(self.batch_size):
            labels[i, self.random.randint(self.num_entities)] = 1.0
        # Check if labels form a probability distribution
        np.testing.assert_allclose(torch.sum(labels, dim=1).numpy(), 1.0)

        # Apply label smoothing
        smooth_labels = apply_label_smoothing(labels=labels, epsilon=self.epsilon, num_classes=self.num_entities)
        # Check if smooth labels form probability distribution
        np.testing.assert_allclose(torch.sum(smooth_labels, dim=1).numpy(), 1.0, rtol=self.relative_tolerance)

    def test_slcwa_label_smoothing(self):
        """Test if output is correct for the sLCWA training loop use case."""
        # Create dummy sLCWA labels
        ones = torch.ones(self.batch_size, 1)
        zeros = torch.zeros(self.batch_size, 1)
        labels = torch.cat([ones, zeros], dim=0)

        # Apply label smoothing
        smooth_labels = apply_label_smoothing(labels=labels, epsilon=self.epsilon, num_classes=self.num_entities)
        exp_true = 1.0 - self.epsilon
        np.testing.assert_allclose(smooth_labels[: self.batch_size], exp_true, rtol=self.relative_tolerance)
        exp_false = self.epsilon / (self.num_entities - 1.0)
        np.testing.assert_allclose(smooth_labels[self.batch_size :], exp_false, rtol=self.relative_tolerance)


@pytest.mark.parametrize("loss_cls", [pykeen.losses.CrossEntropyLoss, pykeen.losses.InfoNCELoss])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("label_smoothing", [None, 0.0, 0.1, 1.0])
@pytest.mark.parametrize("filtering", ["none", "all_kept", "mixed", "all_removed"])
def test_filtered_label_smoothing(loss_cls, reduction, label_smoothing, filtering):
    """Test label smoothing with filtered sLCWA negatives.

    Values and gradients must match cross entropy over each row's positive and retained negatives.
    """
    loss = loss_cls(reduction=reduction)
    positive_scores = torch.tensor([[1.0], [-0.5], [2.0]], dtype=torch.float64, requires_grad=True)
    negative_scores = torch.tensor(
        [[0.0, 2.0, -1.0, 0.5], [1.5, -2.0, 0.5, 3.0], [-1.0, 0.0, 1.0, 2.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    batch_filter = torch.ones_like(negative_scores, dtype=torch.bool)
    if filtering == "mixed":
        batch_filter[0] = torch.tensor([True, False, True, False])
        batch_filter[1] = False
    elif filtering == "all_removed":
        batch_filter[:] = False

    actual = loss.process_slcwa_scores(
        positive_scores=positive_scores,
        negative_scores=negative_scores if filtering == "none" else negative_scores[batch_filter],
        batch_filter=None if filtering == "none" else batch_filter,
        label_smoothing=label_smoothing,
        num_entities=5,
    )

    reference_positives = positive_scores
    reference_negatives = negative_scores
    if isinstance(loss, pykeen.losses.InfoNCELoss):
        reference_positives = (reference_positives - loss.margin) / loss.inverse_softmax_temperature
        reference_negatives = reference_negatives / loss.inverse_softmax_temperature
    row_losses = []
    for positive_row, negative_row, keep in zip(reference_positives, reference_negatives, batch_filter, strict=True):
        row_scores = torch.cat([positive_row, negative_row[keep]]).unsqueeze(0)
        row_losses.append(
            functional.cross_entropy(
                row_scores, torch.zeros(1, dtype=torch.long), label_smoothing=label_smoothing or 0.0
            )
        )
    expected = torch.stack(row_losses)
    expected = expected.mean() if reduction == "mean" else expected.sum()

    assert torch.isfinite(actual)
    torch.testing.assert_close(actual, expected)
    actual_gradients = torch.autograd.grad(actual, (positive_scores, negative_scores), retain_graph=True)
    expected_gradients = torch.autograd.grad(expected, (positive_scores, negative_scores))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(actual_gradient, expected_gradient)
