"""Implementation of CP model."""

from collections.abc import Mapping
from typing import Any, ClassVar

from ..nbase import CUSTOMIZING_REPRESENTATIONS_HINT, ERModel
from ...constants import DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE
from ...nn.modules import CPInteraction
from ...typing import FloatTensor, Hint, Initializer, Normalizer
from ...utils import forbid_kwargs

__all__ = [
    "CP",
]


class CP(ERModel[FloatTensor, FloatTensor, FloatTensor]):
    r"""An implementation of CP as described in [lacroix2018]_ based on [hitchcock1927]_.

    It has separate entity representations for the head and tail role, both a $r \times d$-dimensional matrices.
    Relations are also represented by a $r \times d$-dimensional matrix.
    All three components can be stored as :class:`~pykeen.nn.representation.Embedding`.

    On top of these, :class:`~pykeen.nn.modules.CPInteraction` is applied to obtain scores.

    ---
    name: Canonical Tensor Decomposition
    citation:
        author: Lacroix
        year: 2018
        arxiv: 1806.07297
        link: https://arxiv.org/abs/1806.07297
        github: facebookresearch/kbc
    """

    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        "rank": {"type": int, "low": 2, "high": 2048, "log": True},
    }

    @forbid_kwargs(
        "entity_representations_kwargs",
        "interaction",
        "relation_representations_kwargs",
        message=CUSTOMIZING_REPRESENTATIONS_HINT,
    )
    def __init__(
        self,
        embedding_dim: int = 64,
        rank: int = 64,
        entity_initializer: Hint[Initializer] = None,
        entity_initializer_kwargs: Mapping[str, Any] | None = None,
        entity_normalizer: Hint[Normalizer] = None,
        entity_normalizer_kwargs: Mapping[str, Any] | None = None,
        relation_initializer: Hint[Initializer] = None,
        relation_initializer_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        r"""Initialize the model.

        :param embedding_dim: The entity embedding dimension $d$.
        :param rank: The tensor decomposition rank $k$.
        :param entity_initializer: Entity initializer function. Defaults to None
        :param entity_initializer_kwargs: Keyword arguments to be used when calling the entity initializer
        :param entity_normalizer: Entity normalizer function. Defaults to None
        :param entity_normalizer_kwargs: Keyword arguments to be used when calling the entity normalizer
        :param relation_initializer: Relation initializer function. Defaults to None
        :param relation_initializer_kwargs: Keyword arguments to be used when calling the relation initializer
        :param kwargs: Remaining keyword arguments passed through to :class:`~pykeen.models.ERModel`.
        """
        super().__init__(
            interaction=CPInteraction,
            entity_representations_kwargs=[
                # head representation
                {
                    "shape": (rank, embedding_dim),
                    "initializer": entity_initializer,
                    "initializer_kwargs": entity_initializer_kwargs,
                    "normalizer": entity_normalizer,
                    "normalizer_kwargs": entity_normalizer_kwargs,
                },
                # tail representation
                {
                    "shape": (rank, embedding_dim),
                    "initializer": entity_initializer,
                    "initializer_kwargs": entity_initializer_kwargs,
                    "normalizer": entity_normalizer,
                    "normalizer_kwargs": entity_normalizer_kwargs,
                },
            ],
            relation_representations_kwargs={
                "shape": (rank, embedding_dim),
                "initializer": relation_initializer,
                "initializer_kwargs": relation_initializer_kwargs,
            },
            **kwargs,
        )
