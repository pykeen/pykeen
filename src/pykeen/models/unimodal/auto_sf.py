"""A simple AutoSF-based model."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from ..nbase import CUSTOMIZING_REPRESENTATIONS_HINT, ERModel
from ...constants import DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE
from ...nn.modules import AutoSFInteraction
from ...typing import Representation, Sign
from ...utils import forbid_kwargs

__all__ = [
    "AutoSF",
]

YAGO310_COEFFICIENTS: Sequence[tuple[int, int, int, Sign]] = [
    # diagonal entries
    (0, 0, 0, 1),
    (1, 1, 1, 1),
    (2, 2, 2, 1),
    (3, 3, 3, 1),
    # off-diagonal
    (1, 2, 3, -1),
    (3, 1, 1, -1),
]


class AutoSF(ERModel[Representation, Representation, Representation]):
    r"""An implementation of AutoSF from [zhang2020]_.

    The AutoSF model combines one or more :class:`~pykeen.nn.representation.Embedding`\ s for entities and relations
    with a :class:`~pykeen.nn.modules.AutoSFInteraction` describing the interaction thereof.

    ---
    name: AutoSF
    citation:
        author: Zhang
        year: 2020
        arxiv: 1904.11682
        link: https://arxiv.org/abs/1904.11682
        github: AutoML-Research/AutoSF
    """

    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
    }

    @forbid_kwargs(
        "entity_representations_kwargs",
        "interaction",
        "interaction_kwargs",
        "relation_representations_kwargs",
        message=CUSTOMIZING_REPRESENTATIONS_HINT,
    )
    def __init__(
        self,
        embedding_dim: int = 256,
        num_components: int = 4,
        coefficients: Sequence[tuple[int, int, int, Sign]] = YAGO310_COEFFICIENTS,
        embedding_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        r"""Initialize AutoSF via the :class:`~pykeen.nn.modules.AutoSFInteraction` interaction.

        .. note::
            this variant uses `num_components` entity and relation representations with shared configuration.
            The coefficients should only be in $[0, num_components)$.

        :param embedding_dim:
            the entity embedding dimension $d$ for each block.
        :param num_components:
            the number of components/blocks.
        :param coefficients:
            the coefficients determining the block structure, cf. :class:`~pykeen.nn.modules.AutoSFInteraction`.
        :param embedding_kwargs:
            keyword arguments passed to the entity and relation representation
        :param kwargs:
            remaining keyword arguments passed through to :class:`~pykeen.models.ERModel`.
        """
        embedding_kwargs = embedding_kwargs or {}
        super().__init__(
            interaction=AutoSFInteraction,
            interaction_kwargs={"num_blocks": num_components, "coefficients": coefficients},
            entity_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    **embedding_kwargs,
                )
                for _ in range(num_components)
            ],
            relation_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    **embedding_kwargs,
                )
                for _ in range(num_components)
            ],
            **kwargs,
        )
