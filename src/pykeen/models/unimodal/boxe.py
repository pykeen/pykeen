"""Implementation of the BoxE model."""

from collections.abc import Mapping
from typing import Any, ClassVar

from torch.nn.init import uniform_

from ..nbase import CUSTOMIZING_REPRESENTATIONS_HINT
from ...constants import DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE
from ...losses import NSSALoss
from ...models import ERModel
from ...nn.init import uniform_norm_
from ...nn.modules import BoxEInteraction
from ...typing import FloatTensor, Hint, Initializer
from ...utils import forbid_kwargs

__all__ = [
    "BoxE",
]


class BoxE(
    ERModel[
        tuple[FloatTensor, FloatTensor],
        tuple[FloatTensor, FloatTensor, FloatTensor, FloatTensor, FloatTensor, FloatTensor],
        tuple[FloatTensor, FloatTensor],
    ]
):
    r"""An implementation of BoxE from [abboud2020]_.

    It combines a number of :class:`~pykeen.nn.representation.Embedding` for both entities and relation representations
    with the :class:`~pykeen.nn.modules.BoxEInteraction` function.

    .. note::

        This implementation only currently supports unimodal knowledge graphs consisting only of binary facts,
        whereas the original BoxE applies to arbitrary facts of any arity, i.e., unary facts, binary facts,
        ternary facts, etc. For use on higher-arity knowledge bases, please refer to the original implementation at
        https://www.github.com/ralphabb/BoxE.

    ---
    citation:
        author: Abboud
        year: 2020
        link: https://arxiv.org/abs/2007.06267
        github: ralphabb/BoxE
    """

    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        "p": {"type": int, "low": 1, "high": 2},
    }

    loss_default = NSSALoss
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = {"margin": 3, "adversarial_temperature": 2.0, "reduction": "sum"}

    @forbid_kwargs(
        "entity_representations_kwargs",
        "interaction",
        "interaction_kwargs",
        "relation_representations_kwargs",
        message=CUSTOMIZING_REPRESENTATIONS_HINT,
    )
    def __init__(
        self,
        *,
        embedding_dim: int = 256,
        tanh_map: bool = True,
        p: int = 2,
        power_norm: bool = False,
        entity_initializer: Hint[Initializer] = uniform_norm_,
        entity_initializer_kwargs: Mapping[str, Any] | None = None,
        relation_initializer: Hint[Initializer] = uniform_norm_,  # Has to be scaled as well
        relation_initializer_kwargs: Mapping[str, Any] | None = None,
        relation_size_initializer: Hint[Initializer] = uniform_,  # Has to be scaled as well
        relation_size_initializer_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        r"""Initialize BoxE.

        :param embedding_dim:
            The entity embedding dimension $d$. Defaults to 200. Is usually $d \in [50, 300]$.

        :param tanh_map:
            Whether to use tanh mapping after BoxE computation (defaults to true). The hyperbolic tangent mapping
            restricts the embedding space to the range [-1, 1], and thus this map implicitly
            regularizes the space to prevent loss reduction by growing boxes arbitrarily large.
        :param p:
            The norm used with :func:`torch.linalg.vector_norm`. Typically is 1 or 2.
        :param power_norm:
            Whether to use the p-th power of the $L_p$ norm. It has the advantage of being differentiable around 0,
            and numerically more stable.

        :param entity_initializer:
            Entity initializer function. Defaults to :func:`~pykeen.nn.init.uniform_norm_`
        :param entity_initializer_kwargs:
            Keyword arguments to be used when calling the entity initializer

        :param relation_initializer:
            Relation initializer function. Defaults to :func:`~pykeen.nn.init.uniform_norm_`
        :param relation_initializer_kwargs:
            Keyword arguments to be used when calling the relation initializer
        :param relation_size_initializer:
            Relation initializer function. Defaults to :func:`torch.nn.init.uniform_`
            Defaults to :func:`torch.nn.init.uniform_`
        :param relation_size_initializer_kwargs: Keyword arguments to be used when calling the
            relation matrix initializer

        :param kwargs:
            Remaining keyword arguments passed through to :class:`~pykeen.models.ERModel`.
        """
        super().__init__(
            interaction=BoxEInteraction,
            interaction_kwargs={
                "p": p,
                "power_norm": power_norm,
                "tanh_map": tanh_map,
            },
            entity_representations_kwargs=[  # Base position
                {
                    "shape": embedding_dim,
                    "initializer": entity_initializer,
                    "initializer_kwargs": entity_initializer_kwargs,
                },  # Bump
                # entity bias for head
                {
                    "shape": embedding_dim,
                    "initializer": entity_initializer,
                    "initializer_kwargs": entity_initializer_kwargs,
                },
            ],
            relation_representations_kwargs=[
                # relation position head
                {
                    "shape": embedding_dim,
                    "initializer": relation_initializer,
                    "initializer_kwargs": relation_initializer_kwargs,
                },
                # relation shape head
                {
                    "shape": embedding_dim,
                    "initializer": relation_initializer,
                    "initializer_kwargs": relation_initializer_kwargs,
                },
                # relation size head
                {
                    "shape": (1,),
                    "initializer": relation_size_initializer,
                    "initializer_kwargs": relation_size_initializer_kwargs,
                },
                # relation position tail
                {
                    "shape": embedding_dim,
                    "initializer": relation_initializer,
                    "initializer_kwargs": relation_initializer_kwargs,
                },
                # relation shape tail
                {
                    "shape": embedding_dim,
                    "initializer": relation_initializer,
                    "initializer_kwargs": relation_initializer_kwargs,
                },
                # relation size tail
                {
                    "shape": (1,),
                    "initializer": relation_size_initializer,
                    "initializer_kwargs": relation_size_initializer_kwargs,
                },
            ],
            **kwargs,
        )
