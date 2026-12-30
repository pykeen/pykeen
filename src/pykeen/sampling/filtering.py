r"""Consider the following properties of relation $r$. Because the corruption operations (see Corruption_) are applied independently of triples, the resulting candidate corrupt triples could overlap with known positive triples in $\mathcal{K}$.

===================== ============================================ =========================
Property of :math:`r` Example pair of triples                      Implications
===================== ============================================ =========================
one-to-many           :math:`(h,r,t_1), (h,r,t_2) \in \mathcal{K}` :math:`(h,r,t_2) \in
                                                                   T(h,r,t_1) \cup (h,r,t_1)
                                                                   \in T(h,r,t_2)`
multiple              :math:`(h,r_1,t), (h,r_2,t) \in \mathcal{K}` :math:`(h,r_2,t) \in
                                                                   R(h,r_1,t) \cup (h,r_1,t)
                                                                   \in R(h,r_2,t)`
many-to-one           :math:`(h_1,r,t), (h_2,r,t) \in \mathcal{K}` :math:`(h_2,r,t) \in
                                                                   H(h_1,r,t) \cup (h_1,r,t)
                                                                   \in H(h_2,r,t)`
===================== ============================================ =========================

If no relations in $\mathcal{K}$ satisfy any of the relevant properties for the
corruption schema chosen in negative sampling, then there is guaranteed to be no overlap
between $\mathcal{N}$ and $\mathcal{K}$ such that $\mathcal{N} \cap \mathcal{K} \neq
\emptyset$. However, this scenario is very unlikely for real-world knowledge graphs.

The known positive triples that appear in $\mathcal{N}$ are known false negatives.
Hence, we know that these are incorrect (negative) training examples, and might want to
exclude them to reduce the training noise.

.. warning::

    It should be taken into account that also a corrupted triple that is *not part* of
    the knowledge graph can represent a true fact. These "unknown" false negatives can
    not be removed *a priori* in the filtered setting. The philosophy of the methodology
    again relies on the low number of unknown false negatives such that learning can
    take place.

However, in practice, $\|\mathcal{N}\| \gg \|\mathcal{K}\|$, so the likelihood of
generating a false negative is rather low. Therefore, the additional filter step is
often omitted to lower computational cost. This general observation might not hold for
all entities; e.g., for a hub entity which is connected to many other entities, there
may be a considerable number of false negatives without filtering.

Identifying False Negatives During Training
-------------------------------------------

By default, PyKEEN does *not* filter false negatives from $\mathcal{N}$ during training.
To enable filtering of negative examples during training, the ``filtered`` keyword can
be given to ``negative_sampler_kwargs`` like in:

.. code-block:: python

    results = pipeline(
        dataset="YAGO3-10",
        model="PairRE",
        training_loop="sLCWA",
        negative_sampler="basic",
        negative_sampler_kwargs=dict(
            filtered=True,
        ),
    )

PyKEEN implements several algorithms for filtering with different properties that can be
chosen using the ``filterer`` keyword argument in ``negative_sampler_kwargs``. By
default, the fast *and* exact :class:`~pykeen.sampling.filtering.SortedKeyFilterer` is
used, which packs each triple into a single integer key and looks up negatives via
binary search in a sorted tensor of the known triples' keys. It is pure PyTorch, and
thus also runs on GPU. It can also be activated explicitly with:

.. code-block:: python

    from pykeen.pipeline import pipeline

    results = pipeline(
        dataset="YAGO3-10",
        model="PairRE",
        training_loop="sLCWA",
        negative_sampler="basic",
        negative_sampler_kwargs=dict(
            filtered=True,
            filterer="sorted-key",
        ),
    )

The packed keys need to fit into 64-bit integers, which is the case unless the product
of the number of heads, relations, and tails is at least $2^{63}$. For such very large
graphs, the default falls back to :class:`~pykeen.sampling.filtering.BloomFilterer` (and
logs a warning); if the :class:`~pykeen.sampling.filtering.SortedKeyFilterer` is
requested explicitly, an error is raised instead.

The :class:`~pykeen.sampling.filtering.BloomFilterer` is a fast and approximate
algorithm, which is based on `bloom filters
<https://en.wikipedia.org/wiki/Bloom_filter>`_. The bloom filterer has a configurable
desired error rate, which can be further lowered at the cost of increase in memory and
computation costs.

.. code-block:: python

    from pykeen.pipeline import pipeline

    results = pipeline(
        dataset="YAGO3-10",
        model="PairRE",
        training_loop="sLCWA",
        negative_sampler="basic",
        negative_sampler_kwargs=dict(
            filtered=True,
            filterer="bloom",
            filterer_kwargs=dict(
                error_rate=0.0001,
            ),
        ),
    )

Another exact, but slower implementation is based on Python's built-in sets, the
:class:`~pykeen.sampling.filtering.PythonSetFilterer`. It can be activated with:

.. code-block:: python

    from pykeen.pipeline import pipeline

    results = pipeline(
        dataset="YAGO3-10",
        model="PairRE",
        training_loop="sLCWA",
        negative_sampler="basic",
        negative_sampler_kwargs=dict(
            filtered=True,
            filterer="python-set",
        ),
    )

A fast *and* exact alternative is the
:class:`~pykeen.sampling.filtering.SortedKeyFilterer`, which packs each triple into a
single integer key and looks up negatives via binary search in a sorted tensor of the
known triples' keys. It is pure PyTorch, and thus also runs on GPU. It can be activated
with:

.. code-block:: python

    from pykeen.pipeline import pipeline

    results = pipeline(
        dataset="YAGO3-10",
        model="PairRE",
        training_loop="sLCWA",
        negative_sampler="basic",
        negative_sampler_kwargs=dict(
            filtered=True,
            filterer="sorted-key",
        ),
    )

Identifying False Negatives During Evaluation
---------------------------------------------

In contrast to training, PyKEEN **does** filter false negatives from $\mathcal{N}$
during evaluation by default. To disable the "filtered setting" during evaluation, the
``filtered`` keyword can be given to ``evaluator_kwargs`` like in:

.. code-block:: python

    from pykeen.pipeline import pipeline

    results = pipeline(
        dataset="YAGO3-10",
        model="PairRE",
        evaluator_kwargs=dict(
            filtered=False,
        ),
    )

Filtering during evaluation is implemented differently than in negative sampling:

First, there are no choices between an exact or approximate algorithm via a
:class:`~pykeen.sampling.filtering.Filterer`. Instead, the evaluation filtering can
modify the scores in-place and does so instead of selecting only the non-filtered
entries. The reason is mainly that evaluation always is done in 1:n scoring, and thus,
we gain some efficiently here by keeping the tensor in "dense" shape ``(batch_size,
num_entities)``.

Second, filtering during evaluation has to be correct, and is crucial for reproducing
results from the filtered setting. For evaluation it makes sense to use all information
we have to get as solid evaluation results as possible.
"""  # noqa: E501

import logging
import math
from abc import abstractmethod
from collections.abc import Iterable

import torch
from class_resolver import ClassResolver
from torch import nn

from ..typing import BoolTensor, LongTensor, MappedTriples
from ..utils import triple_tensor_to_set

__all__ = [
    "BloomFilterer",
    "Filterer",
    "PythonSetFilterer",
    "SortedKeyFilterer",
    "SortedKeyOverflowError",
    "filterer_resolver",
    "make_default_filterer",
]

logger = logging.getLogger(__name__)


class Filterer(nn.Module):
    """An interface for filtering methods for negative triples."""

    def forward(
        self,
        negative_batch: MappedTriples,
    ) -> BoolTensor:
        """Filter all proposed negative samples that are positive in the training dataset.

        Normally there is a low probability that proposed negative samples are positive
        in the training datasets and thus act as false negatives. This is expected to
        act as a kind of regularization, since it adds noise signal to the training
        data. However, the degree of regularization is hard to control since the added
        noise signal depends on the ratio of true triples for a given entity relation or
        entity entity pair. Therefore, the effects are hard to control and a researcher
        might want to exclude the possibility of having false negatives in the proposed
        negative triples.

        .. note::

            Filtering is a very expensive task, since every proposed negative sample has
            to be checked against the entire training dataset.

        :param negative_batch: shape: (batch_size, num_negatives, 3) The batch of
            negative triples.

        :returns: shape: (batch_size, num_negatives) A mask, where True indicates that
            the negative sample is valid.
        """
        return ~self.contains(batch=negative_batch)

    @abstractmethod
    def contains(self, batch: MappedTriples) -> BoolTensor:
        """Check whether a triple is contained.

        Supports batching.

        :param batch: shape (batch_size, 3) The batch of triples.

        :returns: shape: (batch_size,) Whether the triples are contained in the training
            triples.
        """
        raise NotImplementedError


class PythonSetFilterer(Filterer):
    """A filterer using Python sets for filtering.

    This filterer is expected to be rather slow due to the conversion from torch long
    tensors to Python tuples. It can still serve as a baseline for performance
    comparison.
    """

    def __init__(self, mapped_triples: MappedTriples) -> None:
        """Initialize the filterer.

        :param mapped_triples: The ID-based triples.
        """
        super().__init__()
        # store set of triples
        self.triples = triple_tensor_to_set(mapped_triples)

    def contains(self, batch: MappedTriples) -> BoolTensor:  # noqa: D102
        return torch.as_tensor(
            data=[tuple(triple) in self.triples for triple in batch.view(-1, 3).tolist()],
            dtype=torch.bool,
            device=batch.device,
        ).view(*batch.shape[:-1])


class BloomFilterer(Filterer):
    """A filterer for negative triples based on the Bloom filter.

    Pure PyTorch, a proper module which can be moved to GPU, and support batch-wise
    computation.

    .. seealso::

        - https://github.com/hiway/python-bloom-filter/ - for calculation of sizes, and
          rough structure of code
        - https://github.com/skeeto/hash-prospector#two-round-functions - for parts of
          the hash function
    """

    #: some prime numbers for tuple hashing
    mersenne: LongTensor

    #: The bit-array for the Bloom filter data structure
    bit_array: BoolTensor

    def __init__(self, mapped_triples: MappedTriples, error_rate: float = 0.001) -> None:
        """Initialize the Bloom filter based filterer.

        :param mapped_triples: The ID-based triples.
        :param error_rate: The desired error rate.
        """
        super().__init__()

        # Allocate bit array
        self.ideal_num_elements = mapped_triples.shape[0]
        size = self.num_bits(num=self.ideal_num_elements, error_rate=error_rate)
        self.register_buffer(name="bit_array", tensor=torch.zeros(size, dtype=torch.bool))
        self.register_buffer(
            name="mersenne",
            tensor=torch.as_tensor(
                data=[2**x - 1 for x in [17, 19, 31]],
                dtype=torch.long,
            ).unsqueeze(dim=0),
        )

        # calculate number of hashing rounds
        self.rounds = self.num_probes(num_elements=self.ideal_num_elements, num_bits=size)

        # index triples
        self.add(triples=mapped_triples)

        # Store some meta-data
        self.error_rate = error_rate

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"error_rate={self.error_rate}, "
            f"size={self.bit_array.shape[0]}, "
            f"rounds={self.rounds}, "
            f"ideal_num_elements={self.ideal_num_elements}, "
            f")"
        )

    @staticmethod
    def num_bits(num: int, error_rate: float = 0.01) -> int:
        """Determine the required number of bits.

        :param num: The number of elements the Bloom filter shall store.
        :param error_rate: The desired error rate.

        :returns: The required number of bits.
        """
        numerator = -1 * num * math.log(error_rate)
        denominator = math.log(2) ** 2
        real_num_bits_m = numerator / denominator
        return math.ceil(real_num_bits_m)

    @staticmethod
    def num_probes(num_elements: int, num_bits: int):
        """Determine the number of probes / hashing rounds.

        :param num_elements: The number of elements.
        :param num_bits: The number of bits, i.e., the size of the Bloom filter.

        :returns: The number of hashing rounds.
        """
        real_num_probes_k = (num_bits / num_elements) * math.log(2)
        return math.ceil(real_num_probes_k)

    def probe(
        self,
        batch: MappedTriples,
    ) -> Iterable[LongTensor]:
        """Iterate over indices from the probes.

        :param batch: shape: (batch_size, 3) A batch of elements.

        :yields: Indices of the k-th round, shape: (batch_size,).
        """
        # pre-hash
        x = (self.mersenne * batch).sum(dim=-1)
        for _ in range(self.rounds):
            # cf. https://github.com/skeeto/hash-prospector#two-round-functions
            x = x ^ (x >> 16)
            x = x * 0x7FEB352D
            x = x ^ (x >> 15)
            x = x * 0x846CA68B
            x = x ^ (x >> 16)
            yield x % self.bit_array.shape[0]

    def add(self, triples: MappedTriples) -> None:
        """Add triples to the Bloom filter."""
        for i in self.probe(batch=triples):
            self.bit_array[i] = True

    def contains(self, batch: MappedTriples) -> BoolTensor:
        """Check whether a triple is contained.

        :param batch: shape (batch_size, 3) The batch of triples.

        :returns: shape: (batch_size,) The result. False guarantees that the element was
            not contained in the indexed triples. True can be erroneous.
        """
        result = batch.new_ones(batch.shape[:-1], dtype=torch.bool)
        for i in self.probe(batch):
            result &= self.bit_array[i]
        return result


class SortedKeyOverflowError(ValueError):
    """Raised if the packed keys of a :class:`SortedKeyFilterer` would overflow 64-bit integers."""


class SortedKeyFilterer(Filterer):
    r"""An exact filterer based on binary search over sorted integer keys.

    Each triple $(h, r, t)$ is packed into a single 64-bit integer key

    .. math::

        k(h, r, t) = (h \cdot n_r + r) \cdot n_t + t

    where $n_h$, $n_r$, and $n_t$ are the (exclusive) upper bounds of the head,
    relation, and tail IDs, respectively. Since $0 \leq r < n_r$ and $0 \leq t < n_t$,
    this is a bijection between triples and keys, i.e., there are no collisions. The
    sorted unique keys of the known triples are stored as a buffer, such that the
    filterer can be moved to GPU via :meth:`torch.nn.Module.to`. Membership queries are
    answered in a vectorized fashion via :func:`torch.searchsorted` followed by an
    equality check.

    Query triples with IDs outside the ranges ``[0, n_h)``, ``[0, n_r)``, or ``[0,
    n_t)`` cannot be contained in the stored triples, and are thus reported as not
    contained (without computing their potentially colliding key).

    If $n_h \cdot n_r \cdot n_t \geq 2^{63}$, the keys would overflow the range of
    ``torch.long``, and a :class:`SortedKeyOverflowError` is raised upon initialization.
    This only happens for very large graphs, e.g., more than $2^{21}$ entities and
    relations each; in this case, use :class:`BloomFilterer` or
    :class:`PythonSetFilterer` instead. When this filterer is used as the default (cf.
    :func:`make_default_filterer`), it automatically falls back to
    :class:`BloomFilterer`.
    """

    #: the sorted unique keys of the stored triples, shape: (num_unique_triples,)
    keys: LongTensor

    #: the maximum valid ID (exclusive) for head, relation, and tail, shape: (3,)
    sizes: LongTensor

    def __init__(
        self,
        mapped_triples: MappedTriples,
        num_entities: int | None = None,
        num_relations: int | None = None,
    ) -> None:
        """Initialize the filterer.

        :param mapped_triples: shape: (num_triples, 3) The ID-based triples.
        :param num_entities: The number of entities. If None, it is inferred from the
            maximum head / tail ID in ``mapped_triples``. Providing a larger value does
            not change the results, but reduces the maximum supported graph size.
        :param num_relations: The number of relations. If None, it is inferred from the
            maximum relation ID in ``mapped_triples``. Providing a larger value does not
            change the results, but reduces the maximum supported graph size.

        :raises ValueError: if ``mapped_triples`` contains negative IDs, or if the
            provided sizes are smaller than the IDs occurring in ``mapped_triples``.
        :raises SortedKeyOverflowError: if the packed keys would overflow 64-bit
            integers.
        """
        super().__init__()
        mapped_triples = torch.as_tensor(mapped_triples, dtype=torch.long)
        # determine the (exclusive) upper bounds for each column
        if mapped_triples.numel():
            if (mapped_triples < 0).any():
                raise ValueError("mapped_triples must not contain negative IDs.")
            max_ids = mapped_triples.max(dim=0).values + 1
            sizes = [int(max_ids[0]), int(max_ids[1]), int(max_ids[2])]
        else:
            sizes = [0, 0, 0]
        if num_entities is not None:
            if num_entities < sizes[0] or num_entities < sizes[2]:
                raise ValueError(
                    f"The given number of entities {num_entities} is smaller than the observed size "
                    f"{max(sizes[0], sizes[2])}."
                )
            sizes[0] = sizes[2] = num_entities
        if num_relations is not None:
            if num_relations < sizes[1]:
                raise ValueError(
                    f"The given number of relations {num_relations} is smaller than the observed size {sizes[1]}."
                )
            sizes[1] = num_relations
        # check for overflow; use Python integers, which have arbitrary precision
        if sizes[0] * sizes[1] * sizes[2] >= 2**63:
            raise SortedKeyOverflowError(
                f"The packed keys for sizes (heads, relations, tails)={tuple(sizes)} would overflow 64-bit integers. "
                f"Use {BloomFilterer.__name__} or {PythonSetFilterer.__name__} instead.",
            )
        self.register_buffer(name="sizes", tensor=torch.as_tensor(sizes, dtype=torch.long))
        self.register_buffer(name="keys", tensor=torch.unique(self._pack(mapped_triples), sorted=True))

    def __repr__(self) -> str:
        h, r, t = self.sizes.tolist()
        return f"{self.__class__.__name__}(num_keys={self.keys.shape[0]}, sizes=({h}, {r}, {t}))"

    def _pack(self, triples: LongTensor) -> LongTensor:
        """Pack triples into keys; assumes that all IDs are in range."""
        h, r, t = triples.unbind(dim=-1)
        # mixed-radix encoding with the head as most significant and the tail as least significant "digit": each
        # position is weighted by the product of the sizes of all less significant positions, i.e.,
        # h * (n_r * n_t) + r * n_t + t.
        return (h * self.sizes[1] + r) * self.sizes[2] + t

    def contains(self, batch: MappedTriples) -> BoolTensor:  # noqa: D102
        # IDs outside the observed ranges cannot be contained; mask them to avoid key collisions / overflow
        in_range = ((batch >= 0) & (batch < self.sizes)).all(dim=-1)
        if self.keys.numel() == 0:
            return torch.zeros_like(in_range)
        query = self._pack(torch.where(in_range.unsqueeze(dim=-1), batch, torch.zeros_like(batch)))
        query = query.reshape(-1)
        index = torch.searchsorted(self.keys, query).clamp_(max=self.keys.shape[0] - 1)
        return (self.keys[index] == query).view(in_range.shape) & in_range


#: A resolver for mapping filterers
filterer_resolver: ClassResolver[Filterer] = ClassResolver.from_subclasses(
    base=Filterer,  # type: ignore[type-abstract]
    default=SortedKeyFilterer,
)


def make_default_filterer(mapped_triples: MappedTriples, **kwargs) -> Filterer:
    """Create the default filterer.

    The default filterer is the exact :class:`SortedKeyFilterer`. For very large graphs,
    where its packed keys would overflow 64-bit integers, it falls back to the
    approximate :class:`BloomFilterer` with default parameters and logs a warning.

    .. note::

        The fallback is only applied for the default filterer. If a
        :class:`SortedKeyFilterer` is requested explicitly, e.g., via
        ``filterer="sorted-key"``, a :class:`SortedKeyOverflowError` is raised instead.

    :param mapped_triples: shape: (num_triples, 3) The ID-based triples.
    :param kwargs: Additional keyword-based arguments passed to
        :class:`SortedKeyFilterer`. They are *not* passed to the fallback
        :class:`BloomFilterer`.

    :returns: The filterer.
    """
    try:
        return SortedKeyFilterer(mapped_triples=mapped_triples, **kwargs)
    except SortedKeyOverflowError as error:
        logger.warning(
            f"Falling back to the approximate {BloomFilterer.__name__} as the default filterer, since "
            f"{SortedKeyFilterer.__name__} cannot be used: {error}",
        )
        return BloomFilterer(mapped_triples=mapped_triples)
