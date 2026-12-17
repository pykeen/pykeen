"""Test the PyKEEN sample weighters."""

from collections.abc import MutableMapping
from typing import Any

import pytest
import torch
import unittest_templates

import pykeen.triples.weights
from pykeen.datasets import Nations
from pykeen.losses import BCEWithLogitsLoss, Loss, MSELoss, SoftplusLoss
from pykeen.models import DistMult
from pykeen.sampling import BasicNegativeSampler
from pykeen.sampling.filtering import PythonSetFilterer
from pykeen.training.slcwa import SLCWATrainingLoop
from pykeen.triples.instances import SLCWABatch
from tests import cases


class RelationFrequencyLossWeighterTests(cases.LossWeightTestCase):
    """Unit test for relation sample weighter."""

    cls = pykeen.triples.weights.RelationLossWeighter

    def _pre_instantiation_hook(self, kwargs: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        kwargs = super()._pre_instantiation_hook(kwargs)
        kwargs["weights"] = torch.rand(size=(self.num_relations,), generator=self.generator)
        return kwargs


class TestLossWeighters(unittest_templates.MetaTestCase[pykeen.triples.weights.LossWeighter]):
    """Test that the loss weighters all have tests."""

    base_cls = pykeen.triples.weights.LossWeighter
    base_test = cases.LossWeightTestCase


@pytest.mark.parametrize("loss_cls", [BCEWithLogitsLoss, SoftplusLoss, MSELoss])
def test_slcwa_filtered_negative_weights_ignored(loss_cls: type[Loss]) -> None:
    """Test that in dense sLCWA, the weights of filtered-out negatives do not affect the loss."""
    generator = torch.Generator().manual_seed(0)
    dataset = Nations()
    mapped_triples = dataset.training.mapped_triples
    positives = mapped_triples[:8]
    sampler = BasicNegativeSampler(mapped_triples=mapped_triples, num_negs_per_pos=6, filterer=PythonSetFilterer)
    negatives, masks = sampler.sample(positive_batch=positives)
    assert masks is not None
    # make sure that some negatives are actually filtered, otherwise the test is meaningless
    assert not masks.all()

    model = DistMult(triples_factory=dataset.training, random_seed=0)
    model.eval()
    loss = loss_cls()
    pos_weights = torch.rand(positives.shape[0], 1, generator=generator)
    neg_weights = torch.rand(negatives.shape[:-1], generator=generator)

    def _loss(neg_weights: torch.Tensor) -> torch.Tensor:
        batch: SLCWABatch = {
            "positives": positives,
            "negatives": negatives,
            "masks": masks,
            "pos_weights": pos_weights,
            "neg_weights": neg_weights,
        }
        with torch.no_grad():
            return SLCWATrainingLoop._process_batch_static(
                model=model, loss=loss, mode=None, batch=batch, start=None, stop=None
            )

    perturbed = neg_weights.clone()
    perturbed[~masks] = 1.0e06
    torch.testing.assert_close(_loss(neg_weights), _loss(perturbed))
