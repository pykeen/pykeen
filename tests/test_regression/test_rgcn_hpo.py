"""Regression tests for R-GCN's interaction search space (issue #1568)."""

import pytest
import torch

from pykeen.datasets import Nations
from pykeen.models import RGCN
from pykeen.nn.modules import ERMLPInteraction


@pytest.mark.parametrize("interaction", RGCN.hpo_default["interaction"]["choices"])
def test_default_interaction(interaction: str) -> None:
    """Each default HPO interaction must work without interaction-specific kwargs."""
    _check_interaction(interaction=interaction)


def test_explicit_ermlp() -> None:
    """ERMLP remains usable when its embedding dimension is provided explicitly."""
    _check_interaction(interaction="ermlp", interaction_kwargs={"embedding_dim": 4})


@pytest.mark.parametrize("interaction", ["ermlp", "ermlpe", "tucker", "proje", "convkb"])
def test_embedding_dim_is_forwarded(interaction: str) -> None:
    """Interactions with dimension-dependent parameters receive the model's embedding dimension."""
    _check_interaction(interaction=interaction)


def test_explicit_embedding_dim_is_kept() -> None:
    """An explicitly given interaction embedding dimension takes precedence."""
    model = RGCN(
        triples_factory=Nations().training,
        embedding_dim=4,
        interaction="ermlp",
        interaction_kwargs={"embedding_dim": 5, "hidden_dim": 3},
    )
    assert isinstance(model.interaction, ERMLPInteraction)
    assert model.interaction.hidden.in_features == 3 * 5
    assert model.interaction.hidden.out_features == 3


def test_instantiated_interaction_is_kept() -> None:
    """A pre-instantiated interaction is used as-is."""
    interaction = ERMLPInteraction(embedding_dim=4)
    model = RGCN(triples_factory=Nations().training, embedding_dim=4, interaction=interaction)
    assert model.interaction is interaction


def _check_interaction(interaction: str, interaction_kwargs: dict[str, int] | None = None) -> None:
    """Check initialization, scoring, and backpropagation on a small graph."""
    training = Nations().training
    model = RGCN(
        triples_factory=training,
        embedding_dim=4,
        num_layers=1,
        interaction=interaction,
        interaction_kwargs=interaction_kwargs,
        edge_dropout=0.0,
        self_loop_dropout=0.0,
        random_seed=0,
    ).cpu()
    scores = model.score_hrt(training.mapped_triples[:4])
    assert scores.shape == (4, 1)
    assert torch.isfinite(scores).all()
    scores.sum().backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert gradients
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
