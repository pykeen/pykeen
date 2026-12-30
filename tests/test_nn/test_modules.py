"""Tests for interaction functions."""

import logging
import unittest
from collections.abc import Collection, Mapping, MutableMapping, Sequence
from typing import Any, ClassVar
from unittest import SkipTest

import numpy as np
import pytest
import torch
import torch.nn.functional
import unittest_templates

import pykeen.models
import pykeen.nn.modules
import pykeen.nn.sim
import pykeen.utils
from pykeen.datasets import Nations
from pykeen.nn import quaternion
from pykeen.typing import LongTensor
from pykeen.utils import (
    clamp_norm,
    complex_normalize,
    einsum,
    ensure_tuple,
    project_entity,
)
from tests import cases

logger = logging.getLogger(__name__)


class ComplExTests(cases.InteractionTestCase):
    """Tests for ComplEx interaction function."""

    cls = pykeen.nn.modules.ComplExInteraction
    dtype = torch.cfloat

    # TODO: we could move this part into the interaction module itself
    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        return (h * r * torch.conj(t)).sum().real


class ConvETests(cases.InteractionTestCase):
    """Tests for ConvE interaction function."""

    cls = pykeen.nn.modules.ConvEInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "embedding_height": 1,
        "embedding_width": 2,
        "kernel_height": 2,
        "kernel_width": 1,
        "embedding_dim": cases.InteractionTestCase.dim,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        t, t_bias = t
        x = torch.cat(
            [
                h.view(
                    1,
                    self.instance.shape_info.input_channels,
                    self.instance.shape_info.image_height,
                    self.instance.shape_info.image_width,
                ),
                r.view(
                    1,
                    self.instance.shape_info.input_channels,
                    self.instance.shape_info.image_height,
                    self.instance.shape_info.image_width,
                ),
            ],
            dim=2,
        )
        x = self.instance.hr2d(x)
        x = x.view(-1, np.prod(x.shape[-3:]))
        x = self.instance.hr1d(x)
        return (x.view(1, -1) * t.view(1, -1)).sum() + t_bias


class ConvKBTests(cases.InteractionTestCase):
    """Tests for ConvKB interaction function."""

    cls = pykeen.nn.modules.ConvKBInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": cases.InteractionTestCase.dim,
        "num_filters": 2 * cases.InteractionTestCase.dim - 1,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        # W_L drop(act(W_C \ast ([h; r; t]) + b_C)) + b_L
        # prepare conv input (N, C, H, W)
        x = torch.stack([x.view(-1) for x in (h, r, t)], dim=1).view(1, 1, -1, 3)
        x = self.instance.conv(x)
        x = self.instance.hidden_dropout(self.instance.activation(x))
        return self.instance.linear(x.view(1, -1))


class CPInteractionTests(cases.InteractionTestCase):
    """Test for the canonical tensor decomposition interaction."""

    cls = pykeen.nn.modules.CPInteraction
    shape_kwargs: ClassVar[Mapping[str, int]] = {
        "k": 3,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        return (h * r * t).sum(dim=(-2, -1))


class CrossETests(cases.InteractionTestCase):
    """Tests for CrossE interaction function."""

    cls = pykeen.nn.modules.CrossEInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": cases.InteractionTestCase.dim,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        r, c_r = r
        instance = self.instance
        assert isinstance(instance, pykeen.nn.modules.CrossEInteraction)
        bias = instance.bias
        activation = instance.activation
        dropout = instance.dropout
        return (dropout(activation(h * c_r + h * r * c_r + bias)) * t).sum()


class DistMultTests(cases.InteractionTestCase):
    """Tests for DistMult interaction function."""

    cls = pykeen.nn.modules.DistMultInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        return (h * r * t).sum(dim=-1)


class DistMATests(cases.InteractionTestCase):
    """Tests for DistMA interaction function."""

    cls = pykeen.nn.modules.DistMAInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        return (h * r).sum() + (r * t).sum() + (h * t).sum()


class ERMLPTests(cases.InteractionTestCase):
    """Tests for ERMLP interaction function."""

    cls = pykeen.nn.modules.ERMLPInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": cases.InteractionTestCase.dim,
        "hidden_dim": 2 * cases.InteractionTestCase.dim - 1,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        instance = self.instance
        assert isinstance(instance, pykeen.nn.modules.ERMLPInteraction)
        x = torch.cat([x.view(-1) for x in (h, r, t)])
        return instance.hidden_to_score(instance.activation(instance.hidden(x)))


class ERMLPETests(cases.InteractionTestCase):
    """Tests for ERMLP-E interaction function."""

    cls = pykeen.nn.modules.ERMLPEInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": cases.InteractionTestCase.dim,
        "hidden_dim": 2 * cases.InteractionTestCase.dim - 1,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        mlp = self.instance.mlp
        x = torch.cat([x.view(1, -1) for x in (h, r)], dim=-1)
        return mlp(x).view(1, -1) @ t.view(-1, 1)


class HolETests(cases.InteractionTestCase):
    """Tests for HolE interaction function."""

    cls = pykeen.nn.modules.HolEInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        h, t = (torch.fft.rfft(x.view(1, -1), dim=-1) for x in (h, t))
        h = torch.conj(h)
        c = torch.fft.irfft(h * t, n=h.shape[-1], dim=-1)
        return (c * r).sum()


class NTNTests(cases.InteractionTestCase):
    """Tests for NTN interaction function."""

    cls = pykeen.nn.modules.NTNInteraction

    num_slices: int = 11
    shape_kwargs: ClassVar[Mapping[str, int]] = {
        "k": 11,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        w, vh, vt, b, u = r
        # f(h,r,t) = u^T act(h^T W t + V [h; t] + b)
        # shapes: w: (k, dim, dim), vh/vt: (k, dim), b/u: (k,), h/t: (dim,)
        # hidden state:
        # 1. "h^T W t"
        x = torch.einsum("d,kde,e", h, w, t)
        # 2. "V [h; t]"
        x = x + torch.cat([vh, vt], dim=-1) @ torch.cat([h, t], dim=-1)
        # 3. "+ b"
        x = x + b
        # activation
        x = self.instance.activation(x)
        # projection
        return (u * x).sum()


class ProjETests(cases.InteractionTestCase):
    """Tests for ProjE interaction function."""

    cls = pykeen.nn.modules.ProjEInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": cases.InteractionTestCase.dim,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        # f(h, r, t) = g(t z(D_e h + D_r r + b_c) + b_p)
        return self.instance.outer_activation(
            (
                t
                * self.instance.inner_activation((self.instance.d_e * h) + (self.instance.d_r * r) + self.instance.b_c)
            ).sum()
            + self.instance.b_p
        )


class QuatETests(cases.InteractionTestCase):
    """Tests for QuatE interaction."""

    cls = pykeen.nn.modules.QuatEInteraction
    shape_kwargs: ClassVar[Mapping[str, int]] = {"k": 4}  # quaternions
    atol = 1.0e-06

    def _exp_score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.FloatTensor:
        # we calculate the scores using the hard-coded formula, instead of utilizing table + einsum
        x = quaternion.hamiltonian_product(*(x.unbind(dim=-1) for x in [h, r]))
        return -(x * t).sum()

    def _get_hrt(self, *shapes):
        h, r, t = super()._get_hrt(*shapes)
        r = quaternion.normalize(r)
        return h, r, t


class RESCALTests(cases.InteractionTestCase):
    """Tests for RESCAL interaction function."""

    cls = pykeen.nn.modules.RESCALInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        # f(h, r, t) = h @ r @ t
        return h.view(1, -1) @ r @ t.view(-1, 1)


class KG2ETests(cases.InteractionTestCase):
    """Tests for KG2E interaction function."""

    cls = pykeen.nn.modules.KG2EInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        assert isinstance(self.instance.similarity, pykeen.nn.sim.NegativeKullbackLeiblerDivergence)
        h_mean, h_var = h
        r_mean, r_var = r
        t_mean, t_var = t
        e_mean, e_var = h_mean - t_mean, h_var + t_var
        p = torch.distributions.MultivariateNormal(loc=e_mean, covariance_matrix=torch.diag(e_var))
        q = torch.distributions.MultivariateNormal(loc=r_mean, covariance_matrix=torch.diag(r_var))
        return -torch.distributions.kl.kl_divergence(p, q)


class KG2EExpectedLikelihoodTests(KG2ETests):
    """Tests for KG2E interaction function with expected likelihood similarity."""

    kwargs: ClassVar[Mapping[str, Any]] = {"similarity": "EL"}

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        assert isinstance(self.instance.similarity, pykeen.nn.sim.ExpectedLikelihood)
        h_mean, h_var = h
        r_mean, r_var = r
        t_mean, t_var = t
        # the integral of the product of the densities of h - t and r
        dist = torch.distributions.MultivariateNormal(loc=r_mean, covariance_matrix=torch.diag(h_var + r_var + t_var))
        return dist.log_prob(h_mean - t_mean)


class TuckerTests(cases.InteractionTestCase):
    """Tests for Tucker interaction function."""

    cls = pykeen.nn.modules.TuckERInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": cases.InteractionTestCase.dim,
    }

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        # DO_{hr}(BN_{hr}(DO_h(BN_h(h)) x_1 DO_r(W x_2 r))) x_3 t
        a = self.instance.relation_dropout(
            (self.instance.core_tensor * r[None, :, None]).sum(dim=1, keepdims=True)
        )  # shape: (embedding_dim, 1, embedding_dim)
        b = self.instance.head_dropout(self.instance.head_batch_norm(h.view(1, -1))).view(-1)  # shape: (embedding_dim)
        c = (b[:, None, None] * a).sum(dim=0, keepdims=True)  # shape: (1, 1, embedding_dim)
        d = self.instance.head_relation_dropout(self.instance.head_relation_batch_norm(c.view(1, -1))).view(
            1, 1, -1
        )  # shape: (1, 1, 1, embedding_dim)
        return (d * t[None, None, :]).sum()


class RotatETests(cases.InteractionTestCase):
    """Tests for RotatE interaction function."""

    cls = pykeen.nn.modules.RotatEInteraction
    dtype = torch.cfloat

    def test_configured_norm(self) -> None:
        """Check that the score uses the configured norm and power of the complex residual."""
        h = torch.tensor([[5 - 3j, -11]], dtype=torch.cfloat)
        r = torch.tensor([[1j, -1j]])
        t = torch.tensor([[1j, -1j]])
        for p, power_norm, expected in [(1, False, -17.0), (2, False, -13.0), (2, True, -169.0)]:
            with self.subTest(p=p, power_norm=power_norm):
                interaction = self.cls(p=p, power_norm=power_norm)
                assert interaction(h=h, r=r, t=t).item() == expected

    def _get_hrt(self, *shapes):
        h, r, t = super()._get_hrt(*shapes)
        # normalize rotations to unit modulus
        r = complex_normalize(r)
        return h, r, t

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        # check for unit modulus
        assert torch.allclose(r.abs(), torch.ones_like(r.abs()))
        d = h * r - t
        return -(d.abs() ** 2).sum(dim=-1).sqrt()


class TransDTests(cases.TranslationalInteractionTests):
    """Tests for TransD interaction function."""

    cls = pykeen.nn.modules.TransDInteraction
    shape_kwargs: ClassVar[Mapping[str, int]] = {
        "e": 3,
    }

    def test_manual_small_relation_dim(self) -> None:
        """Manually test the value of the interaction function."""
        # entity embeddings
        h = t = torch.as_tensor(data=[2.0, 2.0], dtype=torch.float).view(1, 2)
        h_p = t_p = torch.as_tensor(data=[3.0, 3.0], dtype=torch.float).view(1, 2)

        # relation embeddings
        r = torch.as_tensor(data=[4.0], dtype=torch.float).view(1, 1)
        r_p = torch.as_tensor(data=[5.0], dtype=torch.float).view(1, 1)

        # Compute Scores
        scores = self.instance.score_hrt(h=(h, h_p), r=(r, r_p), t=(t, t_p))
        first_score = scores[0].item()
        assert first_score == pytest.approx(-16, abs=0.01)

    def test_manual_big_relation_dim(self) -> None:
        """Manually test the value of the interaction function."""
        # entity embeddings
        h = t = torch.as_tensor(data=[2.0, 2.0], dtype=torch.float).view(1, 2)
        h_p = t_p = torch.as_tensor(data=[3.0, 3.0], dtype=torch.float).view(1, 2)

        # relation embeddings
        r = torch.as_tensor(data=[3.0, 3.0, 3.0], dtype=torch.float).view(1, 3)
        r_p = torch.as_tensor(data=[4.0, 4.0, 4.0], dtype=torch.float).view(1, 3)

        # Compute Scores
        scores = self.instance.score_hrt(h=(h, h_p), r=(r, r_p), t=(t, t_p))
        assert scores.item() == pytest.approx(-27, abs=0.01)

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        assert self.instance.power_norm
        h, h_p = h
        r, r_p = r
        t, t_p = t
        h_bot = project_entity(e=h, e_p=h_p, r_p=r_p)
        t_bot = project_entity(e=t, e_p=t_p, r_p=r_p)
        return -((h_bot + r - t_bot) ** self.instance.p).sum()


class TransETests(cases.TranslationalInteractionTests):
    """Tests for TransE interaction function."""

    cls = pykeen.nn.modules.TransEInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        instance = self.instance
        assert isinstance(instance, pykeen.nn.modules.TransEInteraction)
        assert not instance.power_norm
        return -(h + r - t).norm(p=instance.p, dim=-1)


class TransHTests(cases.TranslationalInteractionTests):
    """Tests for TransH interaction function."""

    cls = pykeen.nn.modules.TransHInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        w_r, d_r = r
        assert not self.instance.power_norm
        h, t = (x - (x * w_r).sum() * w_r for x in (h, t))
        return -(h + d_r - t).norm(p=self.instance.p)


class TransRTests(cases.TranslationalInteractionTests):
    """Tests for TransR interaction function."""

    cls = pykeen.nn.modules.TransRInteraction
    shape_kwargs: ClassVar[Mapping[str, int]] = {
        "e": 3,
    }

    def test_manual(self) -> None:
        """Manually test the value of the interaction function."""
        # Compute Scores
        h = torch.as_tensor(data=[2, 2], dtype=torch.float32).view(1, 2)
        r = torch.as_tensor(data=[4, 4], dtype=torch.float32).view(1, 2)
        m_r = torch.as_tensor(data=[5, 5, 6, 6], dtype=torch.float32).view(1, 2, 2)
        t = torch.as_tensor(data=[2, 2], dtype=torch.float32).view(1, 2)
        scores = self.instance.score_hrt(h=h, r=(r, m_r), t=t)
        first_score = scores[0].item()
        assert first_score == pytest.approx(-32, abs=1.0e-04)

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        r, m_r = r
        assert self.instance.power_norm
        h_bot, t_bot = (clamp_norm(x.unsqueeze(dim=0) @ m_r, p=2, dim=-1, maxnorm=1.0) for x in (h, t))
        return -((h_bot + r - t_bot) ** self.instance.p).sum()


class SETests(cases.TranslationalInteractionTests):
    """Tests for SE interaction function."""

    cls = pykeen.nn.modules.SEInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        r_h, r_t = r
        assert not self.instance.power_norm
        # -\|R_h h - R_t t\|
        h = r_h @ h.unsqueeze(dim=-1)
        t = r_t @ t.unsqueeze(dim=-1)
        return -(h - t).norm(self.instance.p)


class UMTests(cases.TranslationalInteractionTests):
    """Tests for UM interaction function."""

    cls = pykeen.nn.modules.UMInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        assert not r
        assert self.instance.power_norm
        # -\|h - t\|
        return -(h - t).pow(self.instance.p).sum()


class PairRETests(cases.TranslationalInteractionTests):
    """Tests for PairRE interaction function."""

    cls = pykeen.nn.modules.PairREInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        r_h, r_t = r
        s = (h * r_h - t * r_t).norm(self.instance.p)
        if self.instance.power_norm:
            s = s.pow(self.instance.p)
        return -s


class SimplEInteractionTests(cases.InteractionTestCase):
    """Tests for SimplE interaction function."""

    cls = pykeen.nn.modules.SimplEInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        h_fwd, h_bwd = h
        r_fwd, r_bwd = r
        t_fwd, t_bwd = t
        dist_mult = pykeen.nn.modules.DistMultInteraction()
        return 0.5 * dist_mult(h_fwd, r_fwd, t_fwd) + 0.5 * dist_mult(t_bwd, r_bwd, h_bwd)


class MuRETests(cases.TranslationalInteractionTests):
    """Tests for MuRE interaction function."""

    cls = pykeen.nn.modules.MuREInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        h, b_h = h
        r_vec, r_mat = r
        t, b_t = t
        s = (h * r_mat) + r_vec - t
        s = s.norm(p=self.instance.p)
        if self.instance.power_norm:
            s = s.pow(self.instance.p)
        s = -s
        return s + b_h + b_t

    def _additional_score_checks(self, scores) -> None:
        # Since MuRE has offsets, the scores do not need to negative
        pass


class TorusETests(cases.TranslationalInteractionTests):
    """Tests for the TorusE interaction function."""

    cls = pykeen.nn.modules.TorusEInteraction

    def _exp_score(
        self,
        h: torch.FloatTensor,
        r: torch.FloatTensor,
        t: torch.FloatTensor,
        p: int | str = 2,
        power_norm: bool = False,
    ) -> torch.FloatTensor:
        assert not power_norm
        d = h + r - t
        d = d - torch.floor(d)
        d = torch.minimum(d, 1.0 - d)
        return -d.norm(p=p)


class TransFTests(cases.InteractionTestCase):
    """Tests for the TransF interaction function."""

    cls = pykeen.nn.modules.TransFInteraction

    def _exp_score(
        self,
        h: torch.FloatTensor,
        r: torch.FloatTensor,
        t: torch.FloatTensor,
    ) -> torch.FloatTensor:
        left = ((h + r) * t).sum(dim=-1)
        right = (h * (t - r)).sum(dim=-1)
        return left + right


class MonotonicAffineTransformationInteractionTests(cases.InteractionTestCase):
    """Tests for monotonic affine transformation interaction adapter."""

    cls = pykeen.nn.modules.MonotonicAffineTransformationInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "base": pykeen.nn.modules.TransEInteraction(p=2),
    }

    def test_scores(self) -> None:
        raise SkipTest("Not a functional interaction.")

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        # We do not need this, since we do not check for functional consistency anyway
        raise NotImplementedError

    def test_monotonicity(self) -> None:
        """Verify monotonicity."""
        for hs, rs, ts in self._get_test_shapes():
            h, r, t = self._get_hrt(hs, rs, ts)
            s_t = self.instance(h=h, r=r, t=t).view(-1)
            s_o = self.instance.base(h=h, r=r, t=t).view(-1)
            # intra-interaction comparison
            c_t = s_t.unsqueeze(dim=0) > s_t.unsqueeze(dim=1)
            c_o = s_o.unsqueeze(dim=0) > s_o.unsqueeze(dim=1)
            assert (c_t == c_o).all()


class TransformerTests(cases.InteractionTestCase):
    """Tests for the Transformer interaction function."""

    cls = pykeen.nn.modules.TransformerInteraction
    # dimension needs to be divisible by num_heads
    dim = 8
    kwargs: ClassVar[Mapping[str, Any]] = {
        "num_heads": 2,
        "dim_feedforward": 7,
    }

    def _pre_instantiation_hook(self, kwargs: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        kwargs = super()._pre_instantiation_hook(kwargs=kwargs)
        kwargs["input_dim"] = self.dim
        assert self.dim % kwargs["num_heads"] == 0
        return kwargs

    def _exp_score(self, h: torch.FloatTensor, r: torch.FloatTensor, t: torch.FloatTensor) -> torch.FloatTensor:
        x = torch.stack([h, r], dim=0) + self.instance.position_embeddings
        x = self.instance.transformer(src=x.unsqueeze(dim=1))
        x = x.sum(dim=0)
        x = self.instance.final(x).squeeze(dim=0)
        return (x * t).sum()


class MultiLinearTuckerInteractionTests(cases.InteractionTestCase):
    """Tests for multi-linear TuckER."""

    cls = pykeen.nn.modules.MultiLinearTuckerInteraction
    shape_kwargs: ClassVar[Mapping[str, int]] = {"e": 3, "f": 5}

    def _pre_instantiation_hook(self, kwargs: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        kwargs = super()._pre_instantiation_hook(kwargs)
        kwargs["head_dim"] = self.dim
        kwargs["relation_dim"] = self.shape_kwargs["e"]
        kwargs["tail_dim"] = self.shape_kwargs["f"]
        return kwargs

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        return einsum("ijk,i,j,k", self.instance.core_tensor, h, r, t)


class ClampedInteractionTests(unittest.TestCase):
    """Tests for the clamped interaction adapter."""

    def test_head_tail_indices(self):
        """Test that the adapter selects the same head and tail representations as its base."""
        for base, base_kwargs in (
            (pykeen.nn.modules.CPInteraction, None),
            (pykeen.nn.modules.MuREInteraction, {"p": 2}),
            (pykeen.nn.modules.MultiLinearTuckerInteraction, {"head_dim": 3}),
            # no selection: all entity representations are used for both sides
            (pykeen.nn.modules.SimplEInteraction, None),
        ):
            with self.subTest(base=base.__name__):
                instance = pykeen.nn.modules.ClampedInteraction(base=base, base_kwargs=base_kwargs, clamp_score=1.0)
                assert tuple(instance.head_indices) == tuple(instance.base.head_indices)
                assert tuple(instance.tail_indices) == tuple(instance.base.tail_indices)
                assert tuple(instance.head_shape) == tuple(instance.base.head_shape)
                assert tuple(instance.tail_shape) == tuple(instance.base.tail_shape)

    def test_model_with_separate_head_and_tail_representations(self):
        """Test scoring with a base interaction that uses different representations for heads and tails."""
        triples_factory = Nations().training
        model = pykeen.models.ERModel(
            triples_factory=triples_factory,
            interaction=pykeen.nn.modules.ClampedInteraction,
            interaction_kwargs={"base": pykeen.nn.modules.CPInteraction, "clamp_score": 1.0e-03},
            entity_representations_kwargs=[{"shape": (2, 3)}, {"shape": (2, 3)}],
            relation_representations_kwargs={"shape": (2, 3)},
            random_seed=0,
        )
        hrt_batch = triples_factory.mapped_triples[:5]
        scores = model.score_hrt(hrt_batch)
        head = model.entity_representations[0](hrt_batch[:, 0])
        relation = model.relation_representations[0](hrt_batch[:, 1])
        tail = model.entity_representations[1](hrt_batch[:, 2])
        expected = pykeen.nn.modules.CPInteraction()(head, relation, tail).clamp(min=-1.0e-03, max=1.0e-03)
        assert torch.allclose(scores, expected.unsqueeze(dim=-1))


class InteractionTestsTestCase(unittest_templates.MetaTestCase[pykeen.nn.modules.Interaction]):
    """Test for tests for all interaction functions."""

    base_cls = pykeen.nn.modules.Interaction
    base_test = cases.InteractionTestCase
    skip_cls: ClassVar[Collection[type]] = {
        pykeen.nn.modules.Interaction,
        pykeen.nn.modules.NormBasedInteraction,
        pykeen.nn.modules.ClampedInteraction,
        pykeen.nn.modules.DirectionAverageInteraction,
        # FIXME
        pykeen.nn.modules.BoxEInteraction,
    }


class ParallelSliceBatchesTest(unittest.TestCase):
    """Tests for parallel_slice_batches."""

    def _verify(
        self,
        z: Any,
        z_batch: Any,
        dim: int,
        split_size: int,
    ) -> None:
        """Verify a sliced representations."""
        if torch.is_tensor(z):
            assert torch.is_tensor(z_batch)
            assert z.ndim == z_batch.ndim
            for i, (d, d_batch) in enumerate(zip(z.shape, z_batch.shape, strict=False)):
                if i == dim:
                    assert d_batch <= split_size
                    assert d_batch <= d
                else:
                    assert d_batch == d
        else:
            assert not torch.is_tensor(z_batch)
            assert len(z) == len(z_batch)
            for y, y_batch in zip(z, z_batch, strict=False):
                self._verify(z=y, z_batch=y_batch, dim=dim, split_size=split_size)

    def _generate(self, shape: Any) -> Any:
        """Generate dummy representations for the given shape(s)."""
        if not shape:
            return []
        if isinstance(shape[0], tuple):
            # multiple
            return [self._generate(s) for s in shape]
        # single
        return torch.empty(size=shape, device="meta")

    def _test(
        self,
        h_shape: tuple[int, ...] | Sequence[tuple[int, ...]],
        r_shape: tuple[int, ...] | Sequence[tuple[int, ...]],
        t_shape: tuple[int, ...] | Sequence[tuple[int, ...]],
        dim: int,
        split_size: int,
    ) -> None:
        """Test slicing for given representation shapes."""
        h, r, t = (self._generate(s) for s in (h_shape, r_shape, t_shape))
        for batch in pykeen.nn.modules.parallel_slice_batches(h, r, t, split_size=split_size, dim=dim):
            assert len(batch) == 3
            for old, new in zip((h, r, t), batch, strict=False):
                self._verify(old, new, dim, split_size)

    def test_score_t(self) -> None:
        """Test parallel_slice_batches with single representations."""
        s, b, n, d = 2, 3, 7, 5
        self._test(h_shape=(b, 1, d), r_shape=(b, 1, d), t_shape=(1, n, d), dim=1, split_size=s)

    def test_multiple(self) -> None:
        """Test parallel_slice_batches with a multiple representations."""
        s, b, n, d = 2, 3, 7, 5
        self._test(h_shape=((b, 1, d), (b, 1, d, d)), r_shape=(b, 1, d), t_shape=(1, n, d), dim=1, split_size=s)
        self._test(h_shape=(b, 1, d), r_shape=(b, 1, d), t_shape=((1, n, d), (1, n, 2 * d)), dim=1, split_size=s)

    def test_empty(self) -> None:
        """Test parallel_slice_batches with missing relation representations."""
        s, b, n, d = 2, 3, 7, 5
        self._test(h_shape=(b, 1, d), r_shape=[], t_shape=(1, n, d), dim=1, split_size=s)


class TripleRETests(cases.TranslationalInteractionTests):
    """Tests for TripleRE interaction function."""

    cls = pykeen.nn.modules.TripleREInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        assert not self.instance.power_norm
        r_head, r_mid, r_tail = r
        u = self.instance.u
        if u is None:
            u = 0.0
        #  head * (re_head + self.u * e_h) - tail * (re_tail + self.u * e_t) + re_mid
        return -(h * (r_head + u * torch.ones_like(r_head)) - t * (r_tail + u * torch.ones_like(r_tail)) + r_mid).norm(
            p=self.instance.p,
        )


class AutoSFTests(cases.InteractionTestCase):
    """Tests for the AutoSF interaction function."""

    cls = pykeen.nn.modules.AutoSFInteraction
    kwargs: ClassVar[Mapping[str, Any]] = {
        "coefficients": (
            (0, 0, 0, 1),
            (1, 1, 1, -1),
        ),
    }

    def _exp_score(
        self, h: Sequence[torch.FloatTensor], r: Sequence[torch.FloatTensor], t: Sequence[torch.FloatTensor]
    ) -> torch.FloatTensor:
        h, r, t = ensure_tuple(h, r, t)
        instance = self.instance
        assert isinstance(instance, pykeen.nn.modules.AutoSFInteraction)
        return sum(s * (h[i] * r[j] * t[k]).sum(dim=-1) for i, j, k, s in instance.coefficients)


class LineaRETests(cases.TranslationalInteractionTests):
    """Test for LineaRE interaction."""

    cls = pykeen.nn.modules.LineaREInteraction

    def _exp_score(self, h: LongTensor, r: LongTensor, t: LongTensor) -> torch.FloatTensor:
        r_head, r_mid, r_tail = r
        s = h * r_head - t * r_tail + r_mid
        s = s.pow(self.instance.p).sum(dim=-1) if self.instance.power_norm else s.norm(p=self.instance.p)
        return -s
