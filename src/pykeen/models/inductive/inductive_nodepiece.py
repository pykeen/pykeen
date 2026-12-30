"""A wrapper which combines an interaction function with NodePiece entity representations."""

import logging
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import more_itertools
import torch
from class_resolver import Hint, HintOrType, OptionalKwargs

from .base import InductiveERModel
from ..nbase import CUSTOMIZING_REPRESENTATIONS_HINT
from ...constants import DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE
from ...nn import (
    ConcatAggregationCombination,
    DistMultInteraction,
    Interaction,
    NodePieceRepresentation,
    SubsetRepresentation,
    TokenizationRepresentation,
    representation_resolver,
)
from ...nn.node_piece import RelationTokenizer
from ...triples.triples_factory import CoreTriplesFactory
from ...utils import forbid_kwargs

__all__ = [
    "InductiveNodePiece",
]

logger = logging.getLogger(__name__)


class InductiveNodePiece(InductiveERModel):
    """A wrapper which combines an interaction function with NodePiece entity representations from [galkin2021]_.

    This model uses the :class:`~pykeen.nn.node_piece.representation.NodePieceRepresentation` instead of a typical
    :class:`~pykeen.nn.representation.Embedding` to more efficiently store representations.
    ---
    citation:
        author: Galkin
        year: 2021
        link: https://arxiv.org/abs/2106.12144
        github: https://github.com/migalkin/NodePiece
    """

    hpo_default: ClassVar[Mapping[str, Any]] = {
        "embedding_dim": DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
    }

    @forbid_kwargs(
        "entity_representations",
        "entity_representations_kwargs",
        "relation_representations",
        "testing_factory",
        message=CUSTOMIZING_REPRESENTATIONS_HINT,
    )
    def __init__(
        self,
        *,
        triples_factory: CoreTriplesFactory,
        inference_factory: CoreTriplesFactory,
        num_tokens: int = 2,
        embedding_dim: int = 64,
        relation_representations_kwargs: OptionalKwargs = None,
        interaction: HintOrType[Interaction] = DistMultInteraction,
        aggregation: Hint[Callable[[torch.Tensor, int], torch.Tensor]] = None,
        validation_factory: CoreTriplesFactory | None = None,
        test_factory: CoreTriplesFactory | None = None,
        use_inverse_triples: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the model.

        :param triples_factory:
            the triples factory of training triples.
        :param inference_factory:
            the triples factory of inference triples.
        :param validation_factory:
            the triples factory of validation triples.
        :param test_factory:
            the triples factory of testing triples.
        :param num_tokens:
            the number of relations to use to represent each entity, cf.
            :class:`~pykeen.nn.node_piece.representation.NodePieceRepresentation`.
        :param embedding_dim:
            the embedding dimension. Only used if embedding_specification is not given.
        :param relation_representations_kwargs:
            the relation representation parameters
        :param interaction:
            the interaction module, or a hint for it.
        :param aggregation:
            aggregation of multiple token representations to a single entity representation. By default,
            this uses :func:`torch.mean`. If a string is provided, the module assumes that this refers to a top-level
            torch function, e.g. "mean" for :func:`torch.mean`, or "sum" for func:`torch.sum`. An aggregation can
            also have trainable parameters, .e.g., ``MLP(mean(MLP(tokens)))`` (cf. DeepSets from [zaheer2017]_). In
            this case, the module has to be created outside of this component.

            Moreover, we support providing "mlp" as a shortcut to use the MLP aggregation version from [galkin2021]_.

            We could also have aggregations which result in differently shapes output, e.g. a concatenation of all
            token embeddings resulting in shape ``(num_tokens * d,)``. In this case, `shape` must be provided.

            The aggregation takes two arguments: the (batched) tensor of token representations, in shape
            ``(*, num_tokens, *dt)``, and the index along which to aggregate.
        :param use_inverse_triples:
            whether to use inverse relations. Must be True, since the node piece representations require them.
        :param kwargs:
            additional keyword-based arguments passed to :meth:`ERModel.__init__`

        :raises ValueError:
            if ``use_inverse_triples`` is False
        """
        if not use_inverse_triples:
            raise ValueError(
                "Node piece representations require inverse relation representations. Hence, the model has to be "
                "created with use_inverse_triples=True.",
            )

        # always create representations for normal and inverse relations and padding
        relation_representations = representation_resolver.make(
            query=None,
            pos_kwargs=relation_representations_kwargs,
            max_id=2 * triples_factory.real_num_relations + 1,
            shape=embedding_dim,
        )
        if validation_factory is None:
            validation_factory = inference_factory

        super().__init__(
            triples_factory=triples_factory,
            use_inverse_triples=use_inverse_triples,
            interaction=interaction,
            entity_representations=NodePieceRepresentation,
            entity_representations_kwargs={
                "triples_factory": triples_factory,
                "tokenizers": RelationTokenizer,
                "token_representations": relation_representations,
                "aggregation": aggregation,
                "num_tokens": num_tokens,
            },
            relation_representations=SubsetRepresentation(  # hide padding relation
                max_id=2 * triples_factory.real_num_relations,
                base=relation_representations,
            ),
            validation_factory=validation_factory,
            testing_factory=test_factory,
            **kwargs,
        )
        # note: we need to share the aggregation across representations, since the aggregation may have
        #   trainable parameters
        np: NodePieceRepresentation = self.entity_representations[0]
        for representations in self._mode_to_representations.values():
            if len(representations) != 1:
                raise ValueError("Expected len(representations) == 1.")
            np2 = representations[0]
            if not isinstance(np2, NodePieceRepresentation):
                raise TypeError(f"Expected np2 to be of type NodePieceRepresentation, but got {type(np2).__name__}.")
            np2.combination = np.combination

    def create_entity_representation_for_new_triples(
        self, triples_factory: CoreTriplesFactory
    ) -> NodePieceRepresentation:
        """
        Create NodePiece representations for a new triples factory.

        The representations are initialized such that the same relation representations are used, and the aggregation
        is shared.

        :param triples_factory:
            the triples factory used for relation tokenization; must share the same relation to ID mapping.

        :return:
            a new NodePiece entity representation with shared relation tokenization and aggregation.

        :raises ValueError:
            if the number of relations differs.
        """
        if triples_factory.real_num_relations != self.num_real_relations:
            raise ValueError(f"{self.num_real_relations=} != {triples_factory.real_num_relations=} !")
        # note: we cannot ensure the mapping also matches...

        # get relation representations
        relation_repr = more_itertools.one(self.relation_representations)
        if not isinstance(relation_repr, SubsetRepresentation):
            raise TypeError(
                f"Expected relation_repr to be of type SubsetRepresentation, but got {type(relation_repr).__name__}."
            )
        relation_repr = relation_repr.base

        # get combination
        np = more_itertools.one(self.entity_representations)
        if not isinstance(np, NodePieceRepresentation):
            raise TypeError(f"Expected np to be of type NodePieceRepresentation, but got {type(np).__name__}.")
        combination = np.combination
        if not isinstance(combination, ConcatAggregationCombination):
            raise TypeError(
                f"Expected combination to be of type ConcatAggregationCombination, "
                f"but got {type(combination).__name__}."
            )

        # get token representations
        tr = more_itertools.one(np.base)
        if not isinstance(tr, TokenizationRepresentation):
            raise TypeError(f"Expected tr to be of type TokenizationRepresentation, but got {type(tr).__name__}.")
        num_tokens = tr.num_tokens

        # relation representations are shared
        new = NodePieceRepresentation(
            triples_factory=triples_factory,
            tokenizers=RelationTokenizer,
            token_representations=relation_repr,
            aggregation=combination.aggregation,
            num_tokens=num_tokens,
        )

        # share combination weights
        new.combination = np.combination

        return new
