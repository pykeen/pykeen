"""Equivalence tests between grouped and dense sLCWA batch processing."""

import pytest
import torch

from pykeen.datasets import Nations
from pykeen.datasets.base import Dataset
from pykeen.losses import BCEWithLogitsLoss, MarginRankingLoss, SoftplusLoss
from pykeen.models import UM, ComplEx, DistMult, RotatE, TransE
from pykeen.sampling import BasicNegativeSampler, expand_corruption
from pykeen.sampling.filtering import PythonSetFilterer
from pykeen.training.slcwa import SLCWATrainingLoop
from pykeen.triples.instances import GroupedSLCWABatch, SLCWABatch

MODELS = [DistMult, TransE, RotatE, ComplEx, UM]


def _make_batches(*, filtered: bool = False, weighted: bool = False) -> tuple[GroupedSLCWABatch, SLCWABatch, Dataset]:
    dataset = Nations()
    mapped_triples = dataset.training.mapped_triples
    positives = mapped_triples[:8]

    sampler_kwargs = {
        "mapped_triples": mapped_triples,
        "num_negs_per_pos": 6,
        "corruption_scheme": ("head", "tail"),
    }
    if filtered:
        sampler_kwargs["filterer"] = PythonSetFilterer
    sampler = BasicNegativeSampler(**sampler_kwargs)

    corruptions, masks = sampler.sample_grouped(positive_batch=positives)
    grouped_batch: GroupedSLCWABatch = {"positives": positives, "corruptions": corruptions}
    if masks is not None:
        grouped_batch["masks"] = masks

    negatives = torch.cat(
        [expand_corruption(positives, target, replacements) for target, replacements in corruptions.items()], dim=1
    )
    dense_batch: SLCWABatch = {"positives": positives, "negatives": negatives}
    if masks is not None:
        dense_batch["masks"] = torch.cat([masks[target] for target in corruptions], dim=1)

    if weighted:
        h, r, t = positives.unbind(dim=-1)
        pos_weights = (h + r + t + 1).float().unsqueeze(dim=-1)
        grouped_batch["pos_weights"] = pos_weights
        dense_batch["pos_weights"] = pos_weights
        grouped_neg_weights = {}
        dense_neg_weights_list = []
        for target, replacements in corruptions.items():
            if target == "head":
                weights = (replacements + r[:, None] + t[:, None] + 1).float()
            else:
                weights = (h[:, None] + r[:, None] + replacements + 1).float()
            grouped_neg_weights[target] = weights
            dense_neg_weights_list.append(weights)
        grouped_batch["neg_weights"] = grouped_neg_weights
        dense_batch["neg_weights"] = torch.cat(dense_neg_weights_list, dim=1)

    return grouped_batch, dense_batch, dataset


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_grouped_dense_equivalence(model_cls, filtered: bool, weighted: bool):
    """Test that grouped and dense sLCWA batch processing yield the same loss for the same corruptions."""
    torch.manual_seed(0)
    grouped_batch, dense_batch, dataset = _make_batches(filtered=filtered, weighted=weighted)

    model = model_cls(triples_factory=dataset.training, random_seed=0)
    model.eval()  # neutralise dropout/BatchNorm
    loss = BCEWithLogitsLoss() if weighted else MarginRankingLoss()

    loss_grouped = SLCWATrainingLoop._process_batch_static(
        model=model, loss=loss, mode=None, batch=grouped_batch, start=None, stop=None
    )
    loss_dense = SLCWATrainingLoop._process_batch_static(
        model=model, loss=loss, mode=None, batch=dense_batch, start=None, stop=None
    )
    torch.testing.assert_close(loss_grouped, loss_dense)


def test_dense_filtered_weighted():
    """Test that the dense path filters the negative weights alongside the negative scores."""
    torch.manual_seed(0)
    _, dense_batch, dataset = _make_batches(filtered=True, weighted=True)
    mask = dense_batch["masks"]
    # make sure that some negatives are actually filtered, otherwise the test is meaningless
    assert not mask.all()

    model = DistMult(triples_factory=dataset.training, random_seed=0)
    model.eval()
    loss = SoftplusLoss()

    actual = SLCWATrainingLoop._process_batch_static(
        model=model, loss=loss, mode=None, batch=dense_batch, start=None, stop=None
    )

    # manual computation: keep only the non-filtered negatives *and their weights*
    with torch.no_grad():
        positive_scores = model.score_hrt(dense_batch["positives"]).view(-1)
        negative_scores = model.score_hrt(dense_batch["negatives"][mask])
    scores = torch.cat([positive_scores, negative_scores.view(-1)])
    labels = torch.cat([torch.ones_like(positive_scores), torch.zeros(negative_scores.numel())])
    weights = torch.cat([dense_batch["pos_weights"].view(-1), dense_batch["neg_weights"][mask]])
    expected = loss(x=scores, target=labels, weight=weights)
    torch.testing.assert_close(actual.detach().view(()), expected)
