"""Tests for the :mod:`pykeen.nn.sim` submodule."""

import itertools
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, TypeVar

import torch
import unittest_templates

from pykeen.nn.sim import ExpectedLikelihood, KG2ESimilarity, NegativeKullbackLeiblerDivergence
from pykeen.typing import GaussianDistribution
from pykeen.utils import calculate_broadcasted_elementwise_result_shape

SimilarityT = TypeVar("SimilarityT", bound=KG2ESimilarity)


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


class _KG2ESimilarityTestCase(unittest_templates.GenericTestCase[SimilarityT]):
    """Base tests for KG2E similarities, with h, r, and t broadcasting over separate axes."""

    batch_size: int = 2
    num_heads: int = 3
    num_relations: int = 5
    num_tails: int = 7
    d: int = 11

    kwargs: ClassVar[Mapping[str, Any]] = {"exact": True}

    def _get(self, name: Literal["h", "r", "t"]) -> GaussianDistribution:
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


class KullbackLeiblerDivergenceKG2ESimilarityTests(_KG2ESimilarityTestCase[NegativeKullbackLeiblerDivergence]):
    """Tests for the vectorized computation of KL divergences."""

    cls = NegativeKullbackLeiblerDivergence

    def test_against_torch_builtin(self) -> None:
        """Compare value against torch.distributions."""
        # compute using pykeen
        h, r, t = (self._get(name=name) for name in ("h", "r", "t"))
        sim = self.instance(h=h, r=r, t=t)
        sim2 = _torch_kl_similarity(h=h, r=r, t=t)
        assert torch.allclose(sim, sim2), f"Difference: {(sim - sim2).abs()}"

    def test_self_similarity(self) -> None:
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

    def test_value_range(self) -> None:
        """Check the value range."""
        # https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence#Properties
        # divergence >= 0 => similarity = -divergence <= 0
        h, r, t = (self._get(name=name) for name in ("h", "r", "t"))
        sim = self.instance(h=h, r=r, t=t)
        assert (sim <= 0).all()


def _torch_el_similarity(
    h: GaussianDistribution,
    r: GaussianDistribution,
    t: GaussianDistribution,
) -> torch.FloatTensor:
    r"""Compute the expected likelihood using torch.distributions.

    The integral of the product of the Gaussian densities of :math:`h - t` and :math:`r` equals the
    density of :math:`\mathcal{N}(\mu_r, \Sigma_h + \Sigma_r + \Sigma_t)` at :math:`\mu_h - \mu_t`.

    :param h: The head entity Gaussian distribution.
    :param r: The relation Gaussian distribution.
    :param t: The tail entity Gaussian distribution.

    :returns: The log of the expected likelihood, broadcast over the batch dimensions.
    """
    variance = h.diagonal_covariance + r.diagonal_covariance + t.diagonal_covariance
    dist = torch.distributions.Normal(loc=r.mean, scale=variance.sqrt())
    return dist.log_prob(h.mean - t.mean).sum(dim=-1)


class ExpectedLikelihoodKG2ESimilarityTests(_KG2ESimilarityTestCase[ExpectedLikelihood]):
    """Tests for the vectorized computation of the expected likelihood."""

    cls = ExpectedLikelihood

    def test_against_torch_builtin(self) -> None:
        """Compare value against torch.distributions."""
        h, r, t = (self._get(name=name) for name in ("h", "r", "t"))
        sim = self.instance(h=h, r=r, t=t)
        assert sim.shape == (self.batch_size, self.num_heads, self.num_relations, self.num_tails)
        torch.testing.assert_close(sim, _torch_el_similarity(h=h, r=r, t=t))

    def test_unbatched(self) -> None:
        """Check that the normalization constant uses the embedding dimension without batch dimensions."""
        h, r, t = (
            GaussianDistribution(mean=torch.rand(self.d), diagonal_covariance=torch.rand(self.d).exp())
            for _ in range(3)
        )
        sim = self.instance(h=h, r=r, t=t)
        assert sim.ndim == 0
        torch.testing.assert_close(sim, _torch_el_similarity(h=h, r=r, t=t))

    def test_mean_offset_lowers_similarity(self) -> None:
        """Check that moving away from a perfect match lowers the similarity, for both exact values."""
        h, r, t = (self._get(name=name) for name in ("h", "r", "t"))
        perfect = GaussianDistribution(mean=r.mean + t.mean, diagonal_covariance=h.diagonal_covariance)
        perturbed = GaussianDistribution(mean=perfect.mean + 1.0, diagonal_covariance=h.diagonal_covariance)
        for exact in (True, False):
            instance = self.cls(exact=exact)
            assert (instance(h=perfect, r=r, t=t) > instance(h=perturbed, r=r, t=t)).all()

    def test_approximate(self) -> None:
        """Check that ``exact=False`` returns twice the exact similarity, up to a constant offset."""
        h, r, t = (self._get(name=name) for name in ("h", "r", "t"))
        exact = self.instance(h=h, r=r, t=t)
        approximate = self.cls(exact=False)(h=h, r=r, t=t)
        offset = approximate - 2 * exact
        torch.testing.assert_close(offset, torch.full_like(offset, offset.flatten()[0].item()))
