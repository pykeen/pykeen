"""Mocks for tests."""

from collections.abc import Iterable, Mapping
from typing import cast

import torch
from torch import nn

from pykeen.evaluation import Evaluator, MetricResults, RankBasedMetricResults
from pykeen.evaluation.rank_based_evaluator import RankBasedMetricKey
from pykeen.nn import Representation
from pykeen.typing import ExtendedTarget, MappedTriples, RankType, Target

__all__ = [
    "CustomRepresentation",
]


class CustomRepresentation(Representation):
    """A custom representation module with minimal implementation."""

    def __init__(self, num_entities: int, shape: tuple[int, ...] = (2,)) -> None:  # noqa:D107
        super().__init__(max_id=num_entities, shape=shape)
        self.x = nn.Parameter(torch.rand(*shape))

    def _plain_forward(self, indices: torch.LongTensor | None = None) -> torch.FloatTensor:
        n = self.max_id if indices is None else indices.shape[0]
        return self.x.unsqueeze(dim=0).repeat(n, *(1 for _ in self.shape))


class MockEvaluator(Evaluator[RankBasedMetricKey]):
    """A mock evaluator for testing early stopping."""

    def __init__(
        self,
        key: tuple[str, ExtendedTarget, RankType] | None = None,
        values: Iterable[float] | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__()
        self.key = RankBasedMetricResults.key_from_string(s=None if key is None else ".".join((*key[1:], key[0])))
        self.random_state = random_state
        if values is None:
            self.values = self.values_iter = None
        else:
            self.values = tuple(values)
            self.values_iter = iter(self.values)

    def process_scores_(
        self,
        hrt_batch: MappedTriples,
        target: Target,
        scores: torch.FloatTensor,
        true_scores: torch.FloatTensor | None = None,
        dense_positive_mask: torch.FloatTensor | None = None,
    ) -> None:
        pass

    def clear(self) -> None:
        pass

    def finalize(self) -> MetricResults[RankBasedMetricKey]:
        result: MetricResults[RankBasedMetricKey] = RankBasedMetricResults.create_random(self.random_state)
        assert self.values_iter is not None
        if self.key not in result.data:
            raise KeyError(self.key)
        data: dict[RankBasedMetricKey, float] = {**result.data, self.key: next(self.values_iter)}
        return RankBasedMetricResults(data=cast(Mapping[RankBasedMetricKey | str, float], data))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(values={self.values})"
