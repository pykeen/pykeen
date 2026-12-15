"""Tests for the :mod:`pykeen.nn.sim` submodule."""

import itertools
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import torch
from unittest_templates import GenericTestCase

from pykeen.nn.sim import ExpectedLikelihood, NegativeKullbackLeiblerDivergence
from pykeen.typing import GaussianDistribution
from pykeen.utils import calculate_broadcasted_elementwise_result_shape


def test_expected_likelihood() -> None:
    """Compare broadcast scores with Gaussian log densities and check the ranking in both modes."""
    h = GaussianDistribution(
        mean=torch.tensor([[3.0, 1.0, 0.0], [4.0, 2.0, 1.0]]), diagonal_covariance=torch.ones(2, 3)
    )
    r = GaussianDistribution(mean=torch.tensor([1.0, 2.0, 0.0]), diagonal_covariance=torch.tensor([0.5, 1.0, 2.0]))
    t = GaussianDistribution(mean=torch.tensor([2.0, -1.0, 0.0]), diagonal_covariance=torch.ones(3))

    variance = h.diagonal_covariance + r.diagonal_covariance + t.diagonal_covariance
    dist = torch.distributions.Normal(loc=r.mean, scale=variance.sqrt())
    expected = dist.log_prob(h.mean - t.mean).sum(dim=-1)
    scores = ExpectedLikelihood()(h=h, r=r, t=t)
    torch.testing.assert_close(scores, expected)
    approximate = ExpectedLikelihood(exact=False)(h=h, r=r, t=t)
    assert approximate[0] > approximate[1]
    torch.testing.assert_close(approximate[0] - approximate[1], 2 * (expected[0] - expected[1]))


def test_expected_likelihood_unbatched() -> None:
    """The normalization constant depends on the embedding dimension even without a batch axis."""
    x = GaussianDistribution(mean=torch.zeros(3), diagonal_covariance=torch.ones(3))
    score = ExpectedLikelihood()(h=x, r=x, t=x)
    expected = torch.distributions.Normal(0.0, 3.0**0.5).log_prob(x.mean).sum()
    torch.testing.assert_close(score, expected)


def _torch_kl_similarity(
    h: GaussianDistribution,
    r: GaussianDistribution,
    t: GaussianDistribution,
) -> torch.FloatTensor:
    """Compute KL similarity using torch.distributions.

    :param h: shape: (batch_size, num_heads, 1, 1, d) The head entity Gaussian
        distribution.
    :param r: shape: (batch_size, 1, num_relations, 1, d) The relation Gaussian
        distribution.
    :param t: shape: (batch_size, 1, 1, num_tails, d) The tail entity Gaussian
        distribution.

    :returns: torch.Tensor, shape: (s_1, ..., s_k) The KL-divergence.

    .. warning::

        Do not use this method in production code.
    """
    e_mean = h.mean - t.mean
    e_var = h.diagonal_covariance + t.diagonal_covariance

    # allocate result
    batch_size, num_heads, num_relations, num_tails = calculate_broadcasted_elementwise_result_shape(
        e_mean.shape,
        r.mean.shape,
    )[:-1]
    result = h.mean.new_empty(batch_size, num_heads, num_relations, num_tails)
    for bi, hi, ri, ti in itertools.product(
        range(batch_size),
        range(num_heads),
        range(num_relations),
        range(num_tails),
    ):
        # prepare distributions
        e_loc = e_mean[bi, hi, 0, ti, :]
        r_loc = r.mean[bi, 0, ri, 0, :]
        e_cov = torch.diag(e_var[bi, hi, 0, ti, :])
        r_cov = torch.diag(r.diagonal_covariance[bi, 0, ri, 0, :])
        p = torch.distributions.MultivariateNormal(
            loc=e_loc,
            covariance_matrix=e_cov,
        )
        q = torch.distributions.MultivariateNormal(
            loc=r_loc,
            covariance_matrix=r_cov,
        )
        result[bi, hi, ri, ti] = torch.distributions.kl_divergence(p=p, q=q).view(-1)
    return -result


class KullbackLeiblerDivergenceKG2ESimilarityTests(GenericTestCase[NegativeKullbackLeiblerDivergence]):
    """Tests for the vectorized computation of KL divergences."""

    batch_size: int = 2
    num_heads: int = 3
    num_relations: int = 5
    num_tails: int = 7
    d: int = 11

    cls = NegativeKullbackLeiblerDivergence
    kwargs: ClassVar[Mapping[str, Any]] = {"exact": True}

    def _get(self, name: Literal["h", "r", "t"]):
        if name == "h":
            index = 1
            num = self.num_heads
        elif name == "r":
            index = 2
            num = self.num_relations
        elif name == "t":
            index = 3
            num = self.num_tails
        else:
            raise ValueError(name)
        shape = [self.batch_size, 1, 1, 1, self.d]
        shape[index] = num
        mean = torch.rand(*shape)
        # ensure positivity for variance
        vari = torch.rand(*shape).exp()
        return GaussianDistribution(mean, vari)

    def test_against_torch_builtin(self):
        """Compare value against torch.distributions."""
        # compute using pykeen
        h, r, t = (self._get(name=name) for name in ("h", "r", "t"))
        sim = self.instance(h=h, r=r, t=t)
        sim2 = _torch_kl_similarity(h=h, r=r, t=t)
        assert torch.allclose(sim, sim2), f"Difference: {(sim - sim2).abs()}"

    def test_self_similarity(self):
        """Check value of similarity to self."""
        # e: (batch_size, num_heads, num_tails, d)
        # https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence#Properties
        # divergence = 0 => similarity = -divergence = 0
        # (h - t), r
        r = self._get(name="r")
        h = GaussianDistribution(mean=2 * r.mean, diagonal_covariance=0.5 * r.diagonal_covariance)
        t = GaussianDistribution(mean=r.mean, diagonal_covariance=0.5 * r.diagonal_covariance)
        sim = self.instance(h=h, r=r, t=t)
        assert torch.allclose(sim, torch.zeros_like(sim)), f"Sim: {sim}"

    def test_value_range(self):
        """Check the value range."""
        # https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence#Properties
        # divergence >= 0 => similarity = -divergence <= 0
        h, r, t = (self._get(name=name) for name in ("h", "r", "t"))
        sim = self.instance(h=h, r=r, t=t)
        assert (sim <= 0).all()
