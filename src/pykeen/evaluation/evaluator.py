"""Basic structure of a evaluator."""

from __future__ import annotations

import logging
import timeit
import warnings
from abc import ABC, abstractmethod
from collections import ChainMap
from collections.abc import Collection, Hashable, Mapping
from typing import (
    Any,
    ClassVar,
    Generic,
    NamedTuple,
    TypeVar,
    cast,
)

import pandas as pd
import torch
from torch_max_mem import maximize_memory_utilization
from tqdm.autonotebook import tqdm

from ..constants import COLUMN_LABELS, TARGET_TO_INDEX, TARGET_TO_KEY_LABELS
from ..metrics.utils import Metric
from ..models import Model
from ..triples.triples_factory import restrict_triples
from ..triples.utils import get_entities, get_relations
from ..typing import (
    COLUMN_HEAD,
    COLUMN_RELATION,
    COLUMN_TAIL,
    LABEL_HEAD,
    LABEL_RELATION,
    LABEL_TAIL,
    BoolTensor,
    EntityColumn,
    InductiveMode,
    MappedTriples,
    Target,
)
from ..utils import (
    FloatTensor,
    LongTensor,
    determine_maximum_batch_size,
    flatten_dictionary,
    format_relative_comparison,
    get_num_ids,
    normalize_string,
    prepare_filter_triples,
)

__all__ = [
    "Evaluator",
    "MetricResults",
    "create_sparse_positive_filter_",
    "create_sparse_positive_relation_filter_",
    "filter_scores_",
    "normalize_flattened_metric_results",
    "prepare_filter_triples",
]

logger = logging.getLogger(__name__)

# TODO: maybe move into separate module?
MetricKeyType = TypeVar("MetricKeyType", bound=tuple)


class MetricResults(Generic[MetricKeyType]):
    """Results from computing metrics."""

    metrics: ClassVar[Mapping[str, type[Metric]]]
    data: Mapping[MetricKeyType, float]

    def __init__(self, data: Mapping[MetricKeyType | str, float]) -> None:
        """Initialize the result wrapper."""
        self.data = {self.string_or_key_to_key(key): value for key, value in data.items()}

    @classmethod
    @abstractmethod
    def key_from_string(cls, s: str | None) -> MetricKeyType:
        """Parse the metric key from a (un-normalized) string.

        :param s: the metric key, or `None` to get the default key.

        :returns: the fully resolved key as a named tuple
        """
        raise NotImplementedError

    @classmethod
    def key_to_string(cls, s: str | MetricKeyType | None) -> str:
        """Convert a key to a normalized key."""
        return ".".join(cls.string_or_key_to_key(s))

    @classmethod
    def string_or_key_to_key(cls, s: str | MetricKeyType | None) -> MetricKeyType:
        """Convert a key to a named tuple."""
        if s is None or isinstance(s, str):
            s = cls.key_from_string(s)
        return s

    def get_metric(self, name: str | MetricKeyType) -> float:
        """Get the given metric from the results.

        :param name: The name of the metric

        :returns: The value for the metric
        """
        return self.data[self.string_or_key_to_key(name)]

    def to_flat_dict(self) -> Mapping[str, Any]:
        """Get the results as a flattened dictionary."""
        return {self.key_to_string(key): value for key, value in self.data.items()}

    def to_dict(self) -> Mapping[str, Any]:
        """Extract a (potentially nested) JSON-compatible dictionary."""
        # actual type: nested dictionary with string keys
        result: dict[str, Any] = {}
        for compound_key, metric_value in self.data.items():
            partial_result = result
            for key_part in compound_key[:-1]:
                partial_result.setdefault(str(key_part), {})
                partial_result = partial_result[key_part]
            partial_result[str(compound_key[-1])] = metric_value
        return result

    def to_df(self) -> pd.DataFrame:
        """Output the metrics as a pandas dataframe."""
        one_key = next(iter(self.data.keys()))
        # assert isinstance(one_key, NamedTuple)
        # TODO: should we enforce this?
        one_key_nt = cast(NamedTuple, one_key)
        columns = [field.capitalize() for field in one_key_nt._fields] + ["Value"]
        return pd.DataFrame([(*key, value) for key, value in self.data.items()], columns=columns)


class Evaluator(ABC, Generic[MetricKeyType]):
    """An abstract evaluator for KGE models.

    The evaluator encapsulates the computation of evaluation metrics based on head and
    tail scores. To this end, it offers two methods to process a batch of triples
    together with the scores produced by some model. It maintains intermediate results
    in its state, and offers a method to obtain the final results once finished.
    """

    metric_result_cls: type[MetricResults[MetricKeyType]]

    def __init__(
        self,
        filtered: bool = False,
        requires_positive_mask: bool = False,
        batch_size: int | None = None,
        slice_size: int | None = None,
        mode: InductiveMode | None = None,
    ):
        """Initialize the evaluator.

        :param filtered: Should filtered evaluation be performed?
        :param requires_positive_mask: Does the evaluator need access to the masks?
        :param batch_size: >0. Evaluation batch size.
        :param slice_size: >0. The divisor for the scoring function when using slicing
        :param mode: the inductive mode, or None for transductive evaluation
        """
        self.filtered = filtered
        self.requires_positive_mask = requires_positive_mask
        self.batch_size = batch_size
        self.slice_size = slice_size
        self.mode = mode

    @classmethod
    def get_normalized_name(cls) -> str:
        """Get the normalized name of the evaluator."""
        return normalize_string(cls.__name__, suffix=Evaluator.__name__)

    @abstractmethod
    def process_scores_(
        self,
        hrt_batch: MappedTriples,
        target: Target,
        scores: FloatTensor,
        true_scores: FloatTensor | None = None,
        dense_positive_mask: FloatTensor | None = None,
    ) -> None:
        """Process a batch of triples with their computed scores for all entities.

        :param hrt_batch: shape: (batch_size, 3)
        :param target: the prediction target
        :param scores: shape: (batch_size, num_entities)
        :param true_scores: shape: (batch_size, 1)
        :param dense_positive_mask: shape: (batch_size, num_entities) An optional binary
            (0/1) tensor indicating other true entities.
        """
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """Clear buffers and intermediate results."""
        raise NotImplementedError

    @abstractmethod
    def finalize(self) -> MetricResults[MetricKeyType]:
        """Compute the final results, and clear buffers."""
        raise NotImplementedError

    def evaluate(
        self,
        model: Model,
        mapped_triples: MappedTriples,
        batch_size: int | None = None,
        slice_size: int | None = None,
        device: torch.device | None = None,
        use_tqdm: bool = True,
        tqdm_kwargs: Mapping[str, Any] | None = None,
        restrict_entities_to: Collection[int] | None = None,
        restrict_relations_to: Collection[int] | None = None,
        do_time_consuming_checks: bool = True,
        additional_filter_triples: MappedTriples | list[MappedTriples] | None = None,
        pre_filtered_triples: bool = True,
        targets: Collection[Target] = (LABEL_HEAD, LABEL_TAIL),
    ) -> MetricResults[MetricKeyType]:
        """Evaluate metrics for model on mapped triples.

        :param model: The model to evaluate.
        :param mapped_triples: The triples on which to evaluate. The mapped triples
            should *never* contain inverse triples - these are created by the model
            class on the fly.
        :param batch_size: >0 A positive integer used as batch size. Generally chosen as
            large as possible. Defaults to 1 if None.
        :param slice_size: >0 The divisor for the scoring function when using slicing.
        :param device: The device on which the evaluation shall be run. If None is
            given, use the model's device. The model is moved back to its original
            device after the evaluation.
        :param use_tqdm: Should a progress bar be displayed?
        :param tqdm_kwargs: Additional keyword based arguments passed to the progress
            bar.
        :param restrict_entities_to: Optionally restrict the evaluation to the given
            entity IDs. This may be useful if one is only interested in a part of the
            entities, e.g. due to type constraints, but wants to train on all available
            data. For ranking the entities, we still compute all scores for all possible
            replacement entities to avoid irregular access patterns which might decrease
            performance, but the scores will afterward be filtered to only keep those of
            interest. If provided, we assume by default that the triples are already
            filtered, such that it only contains the entities of interest. To explicitly
            filter within this method, pass `pre_filtered_triples=False`.
        :param restrict_relations_to: Optionally restrict the evaluation to the given
            relation IDs. This may be useful if one is only interested in a part of the
            relations, e.g. due to relation types, but wants to train on all available
            data. If provided, we assume by default that the triples are already
            filtered, such that it only contains the relations of interest. To
            explicitly filter within this method, pass `pre_filtered_triples=False`.
        :param do_time_consuming_checks: Whether to perform some time-consuming checks
            on the provided arguments. Currently, this encompasses only: If
            `restrict_entities_to` or `restrict_relations_to` is not `None`, check
            whether the triples have been filtered. Disabling this option can accelerate
            the method. Only effective if `pre_filtered_triples` is set to `True`.
        :param pre_filtered_triples: Whether the triples have been pre-filtered to
            adhere to `restrict_entities_to` / `restrict_relations_to`. When set to
            `True`, and the triples have *not* been filtered, the results may be
            invalid. Pre-filtering the triples accelerates this method, and is
            recommended when evaluating multiple times on the same set of triples.
        :param additional_filter_triples: additional true triples to filter out during
            filtered evaluation.
        :param targets: the prediction targets

        :returns: the evaluation results

        :raises NotImplementedError: if relation prediction evaluation is requested
        :raises ValueError: if the pre_filtered_triples contain unwanted entities (can
            only be detected with the time-consuming checks).
        :raises MemoryError: if the evaluation fails on cpu
        """
        if LABEL_RELATION in targets:
            raise NotImplementedError("cf. https://github.com/pykeen/pykeen/pull/728")
        start = timeit.default_timer()

        # verify that the triples have been filtered
        if pre_filtered_triples and do_time_consuming_checks:
            if restrict_entities_to is not None:
                present_entity_ids = get_entities(triples=mapped_triples)
                unwanted = present_entity_ids.difference(restrict_entities_to)
                if len(unwanted) > 0:
                    raise ValueError(
                        f"mapped_triples contains IDs of entities which are not contained in restrict_entities_to:"
                        f"{unwanted}. This will invalidate the evaluation results.",
                    )
            if restrict_relations_to is not None:
                present_relation_ids = get_relations(triples=mapped_triples)
                unwanted = present_relation_ids.difference(restrict_relations_to)
                if len(unwanted):
                    raise ValueError(
                        f"mapped_triples contains IDs of relations which are not contained in restrict_relations_to:"
                        f"{unwanted}. This will invalidate the evaluation results.",
                    )

        # Filter triples if necessary
        if not pre_filtered_triples and (restrict_entities_to is not None or restrict_relations_to is not None):
            old_num_triples = mapped_triples.shape[0]
            mapped_triples = restrict_triples(
                mapped_triples=mapped_triples,
                entities=restrict_entities_to,
                relations=restrict_relations_to,
            )
            logger.info(f"keeping {format_relative_comparison(mapped_triples.shape[0], old_num_triples)} triples.")

        # Prepare for result filtering
        if self.filtered or self.requires_positive_mask:
            all_pos_triples = prepare_filter_triples(
                mapped_triples=mapped_triples,
                additional_filter_triples=additional_filter_triples,
            )
        else:
            all_pos_triples = None
        original_device = model.device
        device = device or original_device
        tqdm_kwargs = dict(tqdm_kwargs or {})
        if not use_tqdm:
            tqdm_kwargs["disable"] = True
        try:
            result = self._evaluate_on_device(
                model=model,
                mapped_triples=mapped_triples,
                batch_size=batch_size,
                slice_size=slice_size,
                device=device,
                all_pos_triples=all_pos_triples,
                restrict_entities_to=restrict_entities_to,
                targets=targets,
                tqdm_kwargs=tqdm_kwargs,
            )
        except MemoryError:
            if device.type == "cpu":
                raise
            logger.exception(
                "Memory error: falling back to evaluation on cpu. This will incur heavy runtime costs for "
                "reasonably sized datasets and models."
            )
            result = self._evaluate_on_device(
                model=model,
                mapped_triples=mapped_triples,
                batch_size=batch_size,
                slice_size=slice_size,
                device=torch.device("cpu"),
                all_pos_triples=all_pos_triples,
                restrict_entities_to=restrict_entities_to,
                targets=targets,
                tqdm_kwargs=tqdm_kwargs,
            )
        finally:
            # `Module.to` is in-place; undo the move, e.g., when called mid-training or after a fallback to cpu
            model.to(original_device)
        stop = timeit.default_timer()
        logger.info("Evaluation took %.2fs seconds", stop - start)
        return result

    def _evaluate_on_device(
        self,
        model: Model,
        mapped_triples: MappedTriples,
        batch_size: int | None,
        slice_size: int | None,
        device: torch.device,
        all_pos_triples: MappedTriples | None,
        targets: Collection[Target],
        tqdm_kwargs: Mapping[str, Any],
        restrict_entities_to: Collection[int] | None = None,
    ) -> MetricResults:
        """Evaluate the model on the given device."""
        # Ensure evaluation mode
        model.eval()
        # Send model & tensors to device
        model = model.to(device)
        if all_pos_triples is not None:
            all_pos_triples = all_pos_triples.to(device=device)
        mapped_triples = mapped_triples.to(device=device)
        # normalize the restriction to a sorted index tensor: sets are not valid indices, and lists are not hashable
        if restrict_entities_to is not None:
            restrict_entities_to = torch.as_tensor(sorted(set(map(int, restrict_entities_to))), dtype=torch.long).to(
                device=device
            )
        num_triples = mapped_triples.shape[0]
        # no batch size -> automatic memory optimization
        batch_size = determine_maximum_batch_size(batch_size, device, num_triples)
        # no slice size -> automatic memory optimization
        if slice_size is None:
            nums: set[int] = set()
            if {LABEL_HEAD, LABEL_TAIL}.intersection(targets):
                nums.add(model.num_entities)
            if LABEL_RELATION in targets:
                nums.add(model.num_relations)
            slice_size = max(nums)
            logger.debug(f"Automatically set maximum slice size to {slice_size=}")
        # Show progressbar
        with tqdm(
            **ChainMap(
                dict(tqdm_kwargs),
                {
                    "desc": f"Evaluating on {model.device}",
                    "total": num_triples,
                    "unit": "triple",
                    "unit_scale": True,
                },
            )
        ) as progress_bar:
            return evaluate(
                evaluator=self,
                mapped_triples=mapped_triples,
                # note: we provide the *maximum* batch and slice size here; it is reduced if necessary
                batch_size=batch_size,
                slice_size=slice_size,
                progress_bar=progress_bar,
                targets=targets,
                # kwargs
                all_pos_triples=all_pos_triples,
                restrict_entities_to=restrict_entities_to,
                model=model,
                mode=self.mode,
            )


def _optimal_batch_size_group_id(kwargs: Mapping[str, Any]) -> int:
    """Share optimal batch size whenever this hash matches.

    The key consists of the number of evaluation triples, the identity of the evaluator
    and all remaining keyword arguments. Identity is the right notion for the evaluator
    (each instance is optimized separately) and for the model (its architecture, and
    thus memory footprint, is fixed for the lifetime of the instance). Tensors, in
    contrast, are often re-created for each call, e.g., `all_pos_triples` is rebuilt in
    every :meth:`Evaluator.evaluate` call, so their identity would prevent reusing the
    cache across calls (e.g., for periodic evaluation during training) and could even
    produce arbitrary hits after an `id` is reused. Since memory consumption depends
    mainly on their size, they enter the key via `(shape, dtype, device)`.

    This is safe although memory consumption is partially value-dependent: with
    filtering, the output of :func:`create_sparse_positive_filter_` (and the subsequent
    indexing in :func:`filter_scores_`) scales with the number of (batch row, positive
    entity) pairs, i.e., with tensor *values*, whereas the dense temporaries depend on
    shapes only. This already varies between batches within a single evaluation, so no
    key can capture it; an out-of-memory error on a later, denser batch is handled by
    the retry of the memory optimization (the evaluator is cleared). Moreover, a cached
    value only acts as a ceiling (the minimum of the requested and the cached value) and
    is still reduced upon out-of-memory errors. Thus, two calls which share a key but
    differ in content can at worst cost throughput (e.g., through a ceiling learned on
    denser data), but never correctness.

    :param kwargs: the keyword-based parameters of :func:`evaluate`

    :returns: the hash of the group identifier
    """
    ignored_keys = {
        # we ignore keys which clearly do not have an effect on the memory consumptions
        "progress_bar",
        # we ignore batch_size and slice_size as those are optimized
        "batch_size",
        "slice_size",
        # we use mapped_triples' shape instead
        "mapped_triples",
        # we want to separate optimize for each evaluator instance
        "evaluator",
    }
    values: list[Hashable] = [kwargs["mapped_triples"].shape[0], id(kwargs["evaluator"])]
    for key, value in sorted(kwargs.items()):
        if key in ignored_keys:
            continue
        if isinstance(value, torch.Tensor):
            values.append((tuple(value.shape), value.dtype, value.device))
        elif isinstance(value, Hashable):
            values.append(value)
        else:
            warnings.warn(f"Encountered {type(value)=} which cannot be hashed", category=UserWarning, stacklevel=3)
    return hash(tuple(values))


@maximize_memory_utilization(parameter_name=("batch_size", "slice_size"), hasher=_optimal_batch_size_group_id)
@torch.inference_mode()
def evaluate(
    *,
    evaluator: Evaluator,
    mapped_triples: MappedTriples,
    batch_size: int,
    slice_size: int,
    progress_bar: tqdm,
    targets: Collection[Target],
    **kwargs,
) -> MetricResults:
    """Evaluate a model with the given evaluator.

    .. note::

        This method is decorated by maximize_memory_utilization, which reduce the
        parameters `batch_size` and `slice_size`, if necessary due to memory
        constraints.

    :param evaluator: the evaluator instance that is used for evaluation
    :param mapped_triples: the evaluation triples
    :param batch_size: the (maximum) batch size. It will be reduced when (GPU)
        out-of-memory problems occur.
    :param slice_size: the (maximum) slice size. It will be reduced when (GPU)
        out-of-memory problems occur, and batch size reduction could not resolve the
        issue.
    :param progress_bar: whether to display a progress bar
    :param targets: the evaluation targets
    :param kwargs: additional keyword-based parameters are passed to
        :meth:`_evaluate_batch`.

    :returns: the evaluation result
    """
    # todo: maybe we want to have some more keys outside of kwargs for hashing / have more visibility about
    #  what is passed around
    # clear evaluator and reset progress bar (necessary for size-probing / evaluation fallback)
    evaluator.clear()
    progress_bar.reset(total=mapped_triples.shape[0])

    # batch-wise processing
    for batch in mapped_triples.split(split_size=batch_size):
        # the relation_filter can be reused (per batch) when we evaluate head *and* tail predictions
        # (which is the standard setting), cf. create_sparse_positive_filter_
        relation_filter: BoolTensor | None = None
        for target in targets:
            relation_filter = _evaluate_batch(
                batch=batch,
                target=target,
                evaluator=evaluator,
                relation_filter=relation_filter,
                **kwargs,
                slice_size=slice_size,
            )
        # update progress bar with actual batch size
        progress_bar.update(batch.shape[0])
    return evaluator.finalize()


def create_sparse_positive_filter_(
    hrt_batch: MappedTriples,
    all_pos_triples: LongTensor,
    *,
    relation_filter: BoolTensor | None = None,
    filter_col: EntityColumn,
) -> tuple[LongTensor, BoolTensor]:
    """Compute indices of all positives for head- or tail-based filtering.

    For simplicity, only the head-side is described, i.e. filter_col=0. The tail-side is
    processed alike.

    For each (h, r, t) triple in the batch, the entity identifiers are computed such
    that (h', r, t) exists in all positive triples.

    .. seealso::

        :func:`create_sparse_positive_relation_filter_` for relation-based filtering.

    :param hrt_batch: shape: (batch_size, 3) A batch of triples.
    :param all_pos_triples: shape: (num_positive_triples, 3) All positive triples to
        base the filtering on.
    :param relation_filter: shape: (batch_size, num_positive_triples) A boolean mask
        R[i, j] which is True iff the j-th positive triple contains the same relation as
        the i-th triple in the batch.
    :param filter_col: The column along which to filter. Allowed are
        :data:`~pykeen.typing.COLUMN_HEAD`, which corresponds to filtering head-based
        and :data:`~pykeen.typing.COLUMN_TAIL`, which corresponds to filtering
        tail-based.

    :returns: - positives, shape: (m, 2)
              The indices of positives in format [(batch_index, entity_id)].
        - the relation filter for re-usage.

    :raises ValueError: if the `filter_col` is not one of
        :data:`~pykeen.typing.COLUMN_HEAD` or :data:`~pykeen.typing.COLUMN_TAIL`
    """
    if filter_col not in {COLUMN_HEAD, COLUMN_TAIL}:
        raise ValueError(
            f"filter_col must be {COLUMN_HEAD} (head) or {COLUMN_TAIL} (tail), but filter_col={filter_col} was given."
        )

    if relation_filter is None:
        relations = hrt_batch[:, 1:2]
        relation_filter = (all_pos_triples[:, 1:2]).view(1, -1) == relations

    # Split batch
    other_col = 2 - filter_col
    entities = hrt_batch[:, other_col : other_col + 1]

    entity_filter_test = (all_pos_triples[:, other_col : other_col + 1]).view(1, -1) == entities
    filter_batch = (entity_filter_test & relation_filter).nonzero(as_tuple=False)
    filter_batch[:, 1] = all_pos_triples[:, filter_col : filter_col + 1].view(1, -1)[:, filter_batch[:, 1]]

    return filter_batch, relation_filter


def create_sparse_positive_relation_filter_(
    hrt_batch: MappedTriples,
    all_pos_triples: LongTensor,
) -> LongTensor:
    """Compute indices of all positives for relation-based filtering.

    For each (h, r, t) triple in the batch, the relation identifiers are computed such
    that (h, r', t) exists in all positive triples.

    .. seealso::

        :func:`create_sparse_positive_filter_` for head- and tail-based filtering.

    :param hrt_batch: shape: (batch_size, 3) A batch of triples.
    :param all_pos_triples: shape: (num_positive_triples, 3) All positive triples to
        base the filtering on.

    :returns: shape: (m, 2) The indices of positives in format [(batch_index,
        relation_id)].
    """
    # mask[i, j] is True iff the j-th positive triple has the same head and tail as the i-th triple in the batch
    mask = all_pos_triples[:, COLUMN_HEAD].view(1, -1) == hrt_batch[:, COLUMN_HEAD].view(-1, 1)
    mask &= all_pos_triples[:, COLUMN_TAIL].view(1, -1) == hrt_batch[:, COLUMN_TAIL].view(-1, 1)
    filter_batch = mask.nonzero(as_tuple=False)
    filter_batch[:, 1] = all_pos_triples[filter_batch[:, 1], COLUMN_RELATION]
    return filter_batch


def create_dense_positive_mask_(
    zero_tensor: FloatTensor,
    filter_batch: LongTensor,
) -> FloatTensor:
    """Construct dense positive mask.

    :param zero_tensor: shape: (batch_size, num_entities) A tensor of zeros of suitable
        shape.
    :param filter_batch: shape: (m, 2) The indices of all positives in format
        (batch_index, entity_id)

    :returns: The dense positive mask with x[b, i] = 1 iff (b, i) in filter_batch.
    """
    zero_tensor[filter_batch[:, 0], filter_batch[:, 1]] = 1

    return zero_tensor


def filter_scores_(
    scores: FloatTensor,
    filter_batch: LongTensor,
) -> FloatTensor:
    """Filter scores by setting true scores to NaN.

    :param scores: shape: (batch_size, num_entities) The scores for all corrupted
        triples (including the currently considered true triple). Are modified
        *in-place*.
    :param filter_batch: (m, 2) The indices of all positives.

    :returns: A reference to the scores, which have been updated in-place.
    """
    # Bind shape
    num_entities = scores.shape[1]

    # Set all filtered triples to NaN to ensure their exclusion in subsequent calculations
    scores[filter_batch[:, 0], filter_batch[:, 1]] = float("nan")

    # Warn if all entities will be filtered
    # (scores != scores) yields true for all NaN instances (IEEE 754), thus allowing to count the filtered triples.
    if ((scores != scores).sum(dim=1) == num_entities).any():
        logger.warning(
            "User selected filtered metric computation, but all corrupted triples exists also as positive triples",
        )

    return scores


def _evaluate_batch(
    batch: MappedTriples,
    model: Model,
    target: Target,
    evaluator: Evaluator,
    slice_size: int | None,
    all_pos_triples: MappedTriples | None,
    relation_filter: BoolTensor | None,
    restrict_entities_to: LongTensor | None,
    *,
    mode: InductiveMode | None,
) -> BoolTensor | None:
    """Evaluate ranking for batch.

    :param batch: shape: (batch_size, 3) The batch of currently evaluated triples.
    :param model: The model to evaluate.
    :param target: The prediction target.
    :param evaluator: The evaluator
    :param slice_size: An optional slice size for computing the scores.
    :param all_pos_triples: All positive triples (required if filtering is necessary).
    :param relation_filter: The relation filter. Can be reused. It is not used for
        relation prediction, and passed through unchanged, such that it remains
        available for subsequent head or tail predictions on the same batch.
    :param restrict_entities_to: Restriction to evaluate only for these entities.
        Ignored for relation prediction.
    :param mode: the inductive mode, or None for transductive evaluation

    :returns: The relation filter, which can be reused for the same batch, or None if it
        has not been computed.

    :raises ValueError: if all positive triples are required (either due to filtered
        evaluation, or requiring dense masks).
    """
    if target == LABEL_RELATION:
        # the entity restriction does not apply to relation prediction scores
        restrict_entities_to = None

    scores = model.predict(hrt_batch=batch, target=target, slice_size=slice_size, mode=mode)
    column = TARGET_TO_INDEX[target]

    # the true score is required for ranking, independent of whether the filtered protocol is used;
    # filtering only decides whether the *other* positives are masked out beforehand.
    # shape: (batch_size, 1)
    true_scores = scores[torch.arange(0, batch.shape[0]), batch[:, column]].unsqueeze(dim=-1)

    if evaluator.filtered or evaluator.requires_positive_mask:
        if all_pos_triples is None:
            raise ValueError(
                "If filtering_necessary of positive_masks_required is True, all_pos_triples has to be "
                "provided, but is None."
            )

        # Create filter
        if column == COLUMN_RELATION:
            # the relation filter is not applicable to relation-based filtering
            positive_filter = create_sparse_positive_relation_filter_(hrt_batch=batch, all_pos_triples=all_pos_triples)
        else:
            positive_filter, relation_filter = create_sparse_positive_filter_(
                hrt_batch=batch,
                all_pos_triples=all_pos_triples,
                relation_filter=relation_filter,
                filter_col=column,
            )

        if evaluator.filtered:
            # overwrite filtered scores
            scores = filter_scores_(scores=scores, filter_batch=positive_filter)
            # The scores for the true triples have to be rewritten to the scores tensor
            scores[torch.arange(0, batch.shape[0]), batch[:, column]] = true_scores[:, 0]

        # Create a positive mask with the size of the scores from the positive filter
        if evaluator.requires_positive_mask:
            positive_mask = create_dense_positive_mask_(
                zero_tensor=torch.zeros_like(scores), filter_batch=positive_filter
            )
            if restrict_entities_to is not None:
                positive_mask = positive_mask[:, restrict_entities_to]
        else:
            positive_mask = None

    else:
        positive_mask = None

    # Restrict to entities of interest
    if restrict_entities_to is not None:
        scores = scores[:, restrict_entities_to]

    # process scores
    evaluator.process_scores_(
        hrt_batch=batch,
        target=target,
        true_scores=true_scores,
        scores=scores,
        dense_positive_mask=positive_mask,
    )

    return relation_filter


def get_candidate_set_size(
    mapped_triples: MappedTriples,
    restrict_entities_to: Collection[int] | None = None,
    restrict_relations_to: Collection[int] | None = None,
    additional_filter_triples: MappedTriples | list[MappedTriples] | None = None,
    num_entities: int | None = None,
) -> pd.DataFrame:
    """Calculate the candidate set sizes for head/tail prediction for the given triples.

    :param mapped_triples: shape: (n, 3) the evaluation triples
    :param restrict_entities_to: The entity IDs of interest. If None, defaults to all
        entities. cf. :func:`restrict_triples`.
    :param restrict_relations_to: The relations IDs of interest. If None, defaults to
        all relations. cf. :func:`restrict_triples`.
    :param additional_filter_triples: shape: (n, 3) additional filter triples besides
        the evaluation triples themselves. cf. `_prepare_filter_triples`.
    :param num_entities: the number of entities. If not given, this number is inferred
        as the maximum entity ID plus one over all filter triples, since entity IDs are
        dense indices. Ignored if `restrict_entities_to` is given, in which case the
        number of entities is the size of the restriction.

    The candidate set size includes the true entity, i.e., it is the number of entities
    minus the number of *other* known positives for the given (relation, other entity)
    key. This is the same convention as `number_of_options` of
    :class:`~pykeen.evaluation.ranks.Ranks` and the `num_candidates` of the rank-based
    metrics.

    :returns: columns: "index" | "head" | "relation" | "tail" | "head_candidates" |
        "tail_candidates" a dataframe of all evaluation triples, with the number of head
        and tail candidates
    """
    # optionally restrict triples (nop if no restriction)
    mapped_triples = restrict_triples(
        mapped_triples=mapped_triples,
        entities=restrict_entities_to,
        relations=restrict_relations_to,
    )

    # evaluation triples as dataframe
    df_eval = pd.DataFrame(
        data=mapped_triples.numpy(),
        columns=COLUMN_LABELS,
    ).reset_index()

    # determine filter triples
    filter_triples = prepare_filter_triples(
        mapped_triples=mapped_triples,
        additional_filter_triples=additional_filter_triples,
    )
    # de-duplicate, since positives must be counted once, even if the evaluation triples contain duplicates
    filter_triples = filter_triples.unique(dim=0)

    # infer num_entities if not given
    if restrict_entities_to is not None:
        num_entities = len(restrict_entities_to)
    elif not num_entities:
        num_entities = get_num_ids(filter_triples[:, [0, 2]])

    # optionally restrict triples
    filter_triples = restrict_triples(
        mapped_triples=filter_triples,
        entities=restrict_entities_to,
        relations=restrict_relations_to,
    )
    df_filter = pd.DataFrame(
        data=filter_triples.numpy(),
        columns=COLUMN_LABELS,
    )

    # compute candidate set sizes for different targets
    # TODO: extend to relations?
    for target in [LABEL_HEAD, LABEL_TAIL]:
        total = num_entities
        group_keys = TARGET_TO_KEY_LABELS[target]
        df_count = df_filter.groupby(by=group_keys).agg({target: "count"})
        column = f"{target}_candidates"
        df_count[column] = total - df_count[target] + 1
        df_count = df_count.drop(columns=target)
        df_eval = df_eval.merge(df_count, on=group_keys, how="left")

    return df_eval


def normalize_flattened_metric_results(
    result: Mapping[str, Any], metric_result_cls: type[MetricResults] | None = None
) -> Mapping[str, Any]:
    """Flatten metric result dictionary and normalize metric keys.

    :param result: the result dictionary.
    :param metric_result_cls: the metric result class providing metric name
        normalization

    :returns: the flattened metric results with normalized metric names.
    """
    # avoid cyclic imports
    from .rank_based_evaluator import RankBasedMetricResults

    # normalize keys
    if metric_result_cls is None:
        warnings.warn("Please explicitly provide a metric result class.", category=DeprecationWarning, stacklevel=2)
        metric_result_cls = RankBasedMetricResults
    # TODO: find a better way to handle this
    flat_result = flatten_dictionary(result)
    result = {}
    for key, value in flat_result.items():
        try:
            normalized_key = metric_result_cls.key_from_string(key)
        except ValueError as error:
            new_key = key.replace("nondeterministic", "").replace("unknown", "").strip(".").replace("..", ".")
            logger.warning(f"Trying to fix malformed key={key} to key={new_key} (error: {error})")
            normalized_key = metric_result_cls.key_from_string(new_key)
        result[metric_result_cls.key_to_string(normalized_key)] = value
    return result
