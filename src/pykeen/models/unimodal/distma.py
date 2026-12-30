"""Implementation of DistMA."""

from collections.abc import Mapping
from typing import Any, ClassVar

from ..nbase import CUSTOMIZING_REPRESENTATIONS_HINT, ERModel
from ...constants import DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE
from ...nn.modules import DistMAInteraction
from ...typing import FloatTensor, Hint, Initializer, Normalizer
from ...utils import forbid_kwargs

__all__ = [
    "DistMA",
]


class DistMA(ERModel[FloatTensor, FloatTensor, FloatTensor]):
    r"""An implementation of DistMA from [shi2019]_.

    It models entities and relations by $d$-dimensional vectors stored in :class:`~pykeen.nn.representation.Embedding`,
    and the :class:`~pykeen.nn.modules.DistMAInteraction` to obtain triple scores.

    ---
    citation:
        author: Shi
        year: 2019
        link: https://www.aclweb.org/anthology/D19-1075.pdf
    """

    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
    }

    @forbid_kwargs(
        "entity_representations_kwargs",
        "interaction",
        "relation_representations_kwargs",
        message=CUSTOMIZING_REPRESENTATIONS_HINT,
    )
    def __init__(
        self,
        embedding_dim: int = 256,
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
        :param entity_initializer: Entity initializer function. Defaults to None
        :param entity_initializer_kwargs: Keyword arguments to be used when calling the entity initializer
        :param entity_normalizer: Entity normalizer function. Defaults to None
        :param entity_normalizer_kwargs: Keyword arguments to be used when calling the entity normalizer
        :param relation_initializer: Relation initializer function. Defaults to None
        :param relation_initializer_kwargs: Keyword arguments to be used when calling the relation initializer
        :param kwargs: Remaining keyword arguments passed through to :class:`~pykeen.models.ERModel`.
        """
        super().__init__(
            interaction=DistMAInteraction,
            entity_representations_kwargs={
                "shape": embedding_dim,
                "initializer": entity_initializer,
                "initializer_kwargs": entity_initializer_kwargs,
                "normalizer": entity_normalizer,
                "normalizer_kwargs": entity_normalizer_kwargs,
            },
            relation_representations_kwargs={
                "shape": embedding_dim,
                "initializer": relation_initializer,
                "initializer_kwargs": relation_initializer_kwargs,
            },
            **kwargs,
        )
