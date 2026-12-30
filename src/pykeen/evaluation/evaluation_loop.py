"""Evaluation loops for KGE models."""

import dataclasses
import logging
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import Any, Generic, TypeAlias, TypeVar

import numpy as np
import pandas as pd
import torch
from class_resolver import HintOrType, OptionalKwargs
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
from torch_max_mem import maximize_memory_utilization
from tqdm.auto import tqdm

from .evaluator import Evaluator, MetricResults, filter_scores_
from ..constants import COLUMN_LABELS, TARGET_TO_INDEX
from ..models import Model
from ..triples import CoreTriplesFactory, get_mapped_triples
from ..typing import LABEL_HEAD, LABEL_TAIL, InductiveMode, LongTensor, MappedTriples, OneOrSequence, Target
from ..utils import determine_maximum_batch_size, upgrade_to_sequence

__all__ = [
    "AdditionalFilterTriplesHint",
    "EvaluationLoop",
    "LCWAEvaluationDataset",
    "LCWAEvaluationLoop",
]

logger = logging.getLogger(__name__)

BatchType = TypeVar("BatchType")
AdditionalFilterTriplesHint: TypeAlias = OneOrSequence[MappedTriples | CoreTriplesFactory] | None


def _hasher(d: Mapping[str, Any]) -> int:
    """Calculate hash based on ID of dataset.

    This means that we can have separate batch sizes for different evaluation datasets.

    :param d: the dictionary of keyword-based parameters

    :returns: the dataset's ID
    """
    loop: EvaluationLoop = d["loop"]
    return id(loop.dataset)


@maximize_memory_utilization(parameter_name=("batch_size", "slice_size"), hasher=_hasher)
def _evaluate(
    loop: "EvaluationLoop",
    batch_size: int,
    slice_size: int,
    use_tqdm: bool,
    tqdm_kwargs: OptionalKwargs,
    **kwargs: Any,
) -> MetricResults:
    """Run the evaluation loop for a given batch size.

    .. note::

        This method is wrapped into a `MemoryUtilizationMaximizer` instance to
        automatically tune the `batch_size`.

    :param loop: the evaluation loop instance.
    :param batch_size: the batch size
    :param slice_size: The optional slice size.
    :param use_tqdm: whether to use tqdm progress bar
    :param tqdm_kwargs: additional keyword-based parameters for the progress bar
    :param kwargs: additional keyword-based parameters passed to
        :meth:`EvaluationLoop.get_loader`

    :returns: the evaluation results
    """
    # this function may be re-invoked with a smaller batch size after an out-of-memory error; discard any partial
    # results from the failed attempt, otherwise the already processed batches would be counted twice
    loop.evaluator.clear()
    loop.model.eval()
    loader = loop.get_loader(batch_size=batch_size, **kwargs)
    total = len(loader)
    if use_tqdm:
        loader = tqdm(
            loader,
            desc="evaluation",
            total=total,
            unit="batch",
            unit_scale=True,
            **(tqdm_kwargs or {}),
        )
    for batch in loader:
        loop.process_batch(batch=batch, slice_size=slice_size)
    return loop.evaluator.finalize()


class EvaluationLoop(Generic[BatchType]):
    """A base class for evaluation loops."""

    def __init__(
        self,
        model: Model,
        dataset: Dataset[BatchType],
        evaluator: Evaluator,
    ) -> None:
        """Initialize the evaluation loop.

        :param model: the model to evaluate.
        :param dataset: the evaluation dataset
        :param evaluator: the evaluator instance
        """
        self.model = model
        self.evaluator = evaluator
        self.dataset = dataset

    @property
    def mode(self) -> InductiveMode | None:
        """Get the mode from the evaluator."""
        return self.evaluator.mode

    @abstractmethod
    def process_batch(self, batch: BatchType, slice_size: int | None = None) -> None:
        """Process a single batch.

        :param batch: one batch of evaluation samples from the dataset.
        :param slice_size: The optional slice size.
        """
        raise NotImplementedError

    def get_collator(self) -> Callable[..., Any] | None:
        """Get the collator to use for the data loader."""
        return None

    def get_loader(self, batch_size: int, pin_memory: bool = True, **kwargs: Any) -> DataLoader:
        """Create a data loader for a single evaluation round.

        :param batch_size: the batch size
        :param pin_memory: whether to pin memory, cf. :meth:`DataLoader.__init__`
        :param kwargs: additional keyword-based parameters passed to
            :meth:`DataLoader.__init__`

        :returns: a dataloader for the evaluation dataset of the given batch size
        """
        return DataLoader(
            dataset=self.dataset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=pin_memory,
            collate_fn=self.get_collator(),
            **kwargs,
        )

    @torch.inference_mode()
    def evaluate(
        self,
        # batch
        batch_size: int | None = None,
        slice_size: int | None = None,
        # tqdm
        use_tqdm: bool = True,
        tqdm_kwargs: OptionalKwargs = None,
        # data loader
        **kwargs: Any,
    ) -> MetricResults:
        """Evaluate the loop's model on the loop's dataset.

        .. note::

            the contained model will be set to evaluation mode.

        :param batch_size: the batch size. If None, enable automatic memory optimization
            to maximize memory utilization.
        :param slice_size: the slice size. If None, enable automatic slicing.
        :param use_tqdm: whether to use tqdm progress bar
        :param tqdm_kwargs: additional keyword-based parameters passed to tqdm
        :param kwargs: additional keyword-based parameters passed to :meth:`get_loader`

        :returns: the evaluation results.
        """
        # set upper limit of batch size for automatic memory optimization
        batch_size = determine_maximum_batch_size(
            batch_size=batch_size, device=self.model.device, maximum_batch_size=len(self.dataset)
        )
        # set upper limit for slice size
        # TODO: if we knew the targets here, we could guess this better
        if slice_size is None:
            slice_size = max(self.model.num_entities, self.model.num_relations)
        # set model to evaluation mode
        self.model.eval()
        # delegate to AMO wrapper
        return _evaluate(
            loop=self,
            batch_size=batch_size,
            slice_size=slice_size,
            use_tqdm=use_tqdm,
            tqdm_kwargs=tqdm_kwargs,
            **kwargs,
        )


@dataclasses.dataclass
class FilterIndex:
    """An index structure for filtering (roughly following CSR)."""

    # The key-id for each triple, shape: (num_triples,)
    triple_id_to_key_id: np.ndarray

    #: the number of targets for each key, shape: (num_unique_keys + 1,)
    bounds: np.ndarray

    #: the concatenation of unique targets for each key (use bounds to select appropriate sub-array)
    indices: LongTensor

    @classmethod
    def from_df(cls, df: pd.DataFrame, target: Target) -> "FilterIndex":
        """Create index from dataframe.

        :param df: the dataframe, comprising columns [LABEL_HEAD, LABEL_RELATION,
            LABEL_TAIL]
        :param target: the prediction target

        :returns: a filter index object

        :raises ValueError: if some of the expected columns are missing
        """
        # input verification
        expected_columns = set(COLUMN_LABELS)
        if not expected_columns.issubset(df.columns):
            raise ValueError(f"Missing columns: {sorted(expected_columns.difference(df.columns))}")

        # group key = everything except the prediction target
        key = [c for c in df.columns if c != target]
        # initialize data structure
        triple_id_to_key_id = np.empty_like(df.index)
        indices = []
        bounds = [0]
        # group by key
        for key_id, (_, group) in enumerate(df.groupby(by=key)):
            unique_targets = group[target].unique()
            triple_id_to_key_id[group.index] = key_id
            indices.extend(unique_targets)
            bounds.append(len(indices))
        # convert lists to arrays
        indices = torch.as_tensor(indices)
        # instantiate
        return cls(triple_id_to_key_id=triple_id_to_key_id, bounds=np.asarray(bounds), indices=indices)

    def __getitem__(self, item: int) -> np.ndarray:
        # return indices corresponding to the `item`-th triple
        key_id = self.triple_id_to_key_id[item]
        low, high = self.bounds[key_id : key_id + 2]
        return self.indices[low:high]


class LCWAEvaluationDataset(Dataset[Mapping[Target, tuple[MappedTriples, torch.Tensor | None]]]):
    """A dataset for link prediction evaluation."""

    filter_indices: Mapping[Target, FilterIndex] | None

    def __init__(
        self,
        *,
        mapped_triples: MappedTriples | None = None,
        factory: CoreTriplesFactory | None = None,
        targets: Collection[Target] | None = None,
        filtered: bool = True,
        additional_filter_triples: AdditionalFilterTriplesHint = None,
    ) -> None:
        """Create a PyTorch dataset for link prediction evaluation.

        :param mapped_triples: shape: (n, 3) the ID-based triples
        :param factory: the triples factory. Only used of `mapped_triples` is None
        :param targets: the prediction targets. Defaults to head and tail prediction
        :param filtered: whether to use filtered evaluation, i.e., prepare filter
            indices
        :param additional_filter_triples: additional filter triples to use for creating
            the filter
        """
        super().__init__()

        # input normalization
        if targets is None:
            targets = [LABEL_HEAD, LABEL_TAIL]
        mapped_triples = get_mapped_triples(mapped_triples=mapped_triples, factory=factory)
        # note: a single tensor or triples factory is a valid hint, and neither has a meaningful truth value;
        # hence we normalize to a sequence before checking whether anything was passed at all
        additional_filter_triples = (
            [] if additional_filter_triples is None else list(upgrade_to_sequence(additional_filter_triples))
        )

        self.mapped_triples = mapped_triples
        self.num_triples = mapped_triples.shape[0]
        self.targets = tuple(targets)

        # prepare filter indices if required
        if filtered:
            if not additional_filter_triples:
                logger.warning("Enabled filtered evaluation, but not additional filter triples are passed.")
            df = pd.DataFrame(
                data=torch.cat([mapped_triples, *(get_mapped_triples(x) for x in additional_filter_triples)]),
                columns=COLUMN_LABELS,
            )
            self.filter_indices = {target: FilterIndex.from_df(df=df, target=target) for target in targets}
        else:
            if additional_filter_triples:
                logger.warning("Passed additional filter triples, but filtered evaluation is disabled.")
            self.filter_indices = None

    @property
    def num_targets(self) -> int:
        """Return the number of targets."""
        return len(self.targets)

    def __len__(self) -> int:
        return self.num_triples * self.num_targets

    def __getitem__(self, index: int) -> tuple[Target, MappedTriples, LongTensor | None]:
        # sorted by target -> most of the batches only have a single target
        target_id, index = divmod(index, self.num_triples)
        target = self.targets[target_id]
        triple = self.mapped_triples[index, :]
        nnz = None if self.filter_indices is None else self.filter_indices[target][index]
        return target, triple, nnz

    @staticmethod
    def collate(
        batch: Iterable[tuple[Target, MappedTriples, LongTensor | None]],
    ) -> Mapping[Target, tuple[MappedTriples, torch.Tensor | None]]:
        """Collate batches by grouping by target."""
        # group by target
        triples: defaultdict[Target, list[LongTensor]] = defaultdict(list)
        nnz: defaultdict[Target, list[LongTensor]] = defaultdict(list)
        for target, triple, opt_nnz in batch:
            triples[target].append(triple)
            if opt_nnz is not None:
                nnz[target].append(opt_nnz)

        # stack groups into a single tensor
        result = {}
        for target in triples:
            target_triples = torch.stack(triples[target])
            if target in nnz:
                batch_ids = []
                target_nnz = nnz[target]
                for batch_id, size in enumerate(map(len, target_nnz)):
                    batch_ids.append(torch.full(size=(size,), fill_value=batch_id, dtype=torch.long))
                batch_ids = torch.cat(batch_ids)
                target_nnz = torch.cat(target_nnz)
                sparse_filter_mask = torch.stack([batch_ids, target_nnz], dim=-1)
            else:
                sparse_filter_mask = None
            result[target] = (target_triples, sparse_filter_mask)

        return result


class LCWAEvaluationLoop(EvaluationLoop[Mapping[Target, MappedTriples]]):
    r"""Evaluation loop using 1:n scoring.

    For brevity, we only describe evaluation for tail prediction. Let $(h, r, t) \in
    \mathcal{T}_{eval}$ denote an evaluation triple. Then, we calculate scores for all
    triples $(h, r, t')$ with $t' \in \mathcal{E}$, i.e., for replacing the true tail
    $t$ by all entities.
    """

    def __init__(
        self,
        triples_factory: CoreTriplesFactory,
        evaluator: HintOrType[Evaluator] = None,
        evaluator_kwargs: OptionalKwargs = None,
        targets: Collection[Target] = (LABEL_HEAD, LABEL_TAIL),
        additional_filter_triples: AdditionalFilterTriplesHint = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the evaluation loop.

        :param triples_factory: the evaluation triples factory
        :param evaluator: the evaluator, or a hint thereof
        :param evaluator_kwargs: additional keyword-based parameters for instantiating
            the evaluator
        :param targets: the prediction targets.
        :param additional_filter_triples: additional filter triples to use for creating
            the filter
        :param kwargs: additional keyword-based parameters passed to
            :meth:`EvaluationLoop.__init__`. Should not contain the keys `dataset` or
            `evaluator`.
        """
        # avoid cyclic imports
        from . import evaluator_resolver

        # TODO: it would be better to allow separate batch sizes for entity/relation prediction
        evaluator = evaluator_resolver.make(evaluator, pos_kwargs=evaluator_kwargs)
        super().__init__(
            dataset=LCWAEvaluationDataset(
                factory=triples_factory,
                targets=targets,
                filtered=evaluator.filtered or evaluator.requires_positive_mask,
                additional_filter_triples=additional_filter_triples,
            ),
            evaluator=evaluator,
            **kwargs,
        )
        self.targets = targets

    def get_collator(self):  # noqa: D102
        return LCWAEvaluationDataset.collate

    def process_batch(self, batch: Mapping[Target, MappedTriples], slice_size: int | None = None) -> None:  # noqa: D102
        # note: most of the time, this loop will only make a single iteration, since the evaluation dataset typically is
        #       not shuffled, and contains evaluation ranking tasks sorted by target
        for target, (hrt_batch, filter_batch) in batch.items():
            # TODO: in theory, we could make a single score calculation for e.g.,
            # {(h, r, t1), (h, r, t1), ..., (h, r, tk)}
            # predict scores for all candidates
            scores = self.model.predict(hrt_batch=hrt_batch, target=target, mode=self.mode, slice_size=slice_size)
            dense_positive_mask = None

            # the true score is required for ranking, independent of whether the filtered protocol is used;
            # filtering only decides whether the *other* positives are masked out beforehand.
            batch_ids = torch.arange(scores.shape[0], device=scores.device)
            target_ids = hrt_batch[:, TARGET_TO_INDEX[target]]
            # shape: (batch_size, 1)
            true_scores = scores[batch_ids, target_ids, None]

            # filter scores
            if self.evaluator.filtered:
                if filter_batch is None:
                    raise AssertionError("Filter indices are required to filter scores.")
                # replace by nan
                scores = filter_scores_(scores=scores, filter_batch=filter_batch)
                # rewrite true scores
                scores[batch_ids, target_ids] = true_scores[:, 0]

            # create dense positive masks
            # TODO: afaik, dense positive masks are not used on GPU -> we do not need to move the masks around
            # note: an evaluator may require *both* filtering and the dense masks
            if self.evaluator.requires_positive_mask:
                if filter_batch is None:
                    raise AssertionError("Filter indices are required to create dense positive masks.")
                dense_positive_mask = torch.zeros_like(scores, dtype=torch.bool, device=filter_batch.device)
                # filter_batch is given as (batch_id, entity_id) pairs
                dense_positive_mask[filter_batch[:, 0], filter_batch[:, 1]] = True

            # delegate processing of scores to the evaluator
            self.evaluator.process_scores_(
                hrt_batch=hrt_batch,
                target=target,
                scores=scores,
                true_scores=true_scores,
                dense_positive_mask=dense_positive_mask,
            )
