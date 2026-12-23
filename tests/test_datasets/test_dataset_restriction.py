"""Test datasets."""

from __future__ import annotations

import random
from collections.abc import Collection
from typing import Any, NamedTuple

import pytest
import torch

from pykeen.datasets.base import Dataset, EagerDataset
from pykeen.datasets.utils import get_dataset
from pykeen.triples import CoreTriplesFactory


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    """Fixture for a dataset."""
    return get_dataset(dataset="nations")


def test_restrict_short_cut(dataset: Dataset) -> None:
    """Test trivial dataset restriction."""
    assert dataset.restrict() is dataset


def assert_equal_except_meta(a: Dataset, b: Dataset) -> None:
    """Verify that two datasets are the same except some metadata."""
    assert a is not b
    assert a.num_entities == b.num_entities
    assert a.num_relations == b.num_relations
    assert a.training == b.training
    assert a.testing == b.testing
    assert (a.validation is None) == (b.validation is None)
    assert a.validation == b.validation


def test_trivial(dataset: Dataset) -> None:
    """Test trivial restriction."""
    assert_equal_except_meta(dataset, dataset.restrict(entities=range(dataset.num_entities)))
    assert_equal_except_meta(dataset, dataset.restrict(relations=range(dataset.num_relations)))
    assert_equal_except_meta(dataset, dataset.restrict(entities=[], invert_entity_selection=True))
    assert_equal_except_meta(dataset, dataset.restrict(relations=[], invert_relation_selection=True))


@pytest.fixture
def rng() -> random.Random:
    """Fixture for random seed."""
    return random.Random(x=42)  # noqa: S311


class PartialCase(NamedTuple):
    """One part of the test case (either entities or relations)."""

    selection: Collection[int] | None
    invert: bool
    max_ids: int


def _make_partial_case(ratio: float, max_id: int, invert: bool, rng: random.Random) -> PartialCase:
    """Make a partial case."""
    if ratio >= 1:
        return PartialCase(selection=None, invert=invert, max_ids=max_id)
    num = int(max_id * ratio)
    all_ids = range(max_id)
    selected = rng.sample(all_ids, k=num)
    if invert:
        return PartialCase(selection=selected, invert=invert, max_ids=max_id - num)
    return PartialCase(selection=selected, invert=invert, max_ids=num)


@pytest.fixture(params=[(0.4, False), (1.0, False), (0.5, True)], ids=str)
def entity_case(request, dataset: Dataset, rng: random.Random) -> PartialCase:
    """Create case part for entities."""
    ratio, invert = request.param
    return _make_partial_case(ratio=ratio, max_id=dataset.num_entities, invert=invert, rng=rng)


@pytest.fixture(params=[(0.4, False), (1.0, False), (0.5, True)], ids=str)
def relation_case(request, dataset: Dataset, rng: random.Random) -> PartialCase:
    """Create case part for relations."""
    ratio, invert = request.param
    return _make_partial_case(ratio=ratio, max_id=dataset.num_relations, invert=invert, rng=rng)


class Case(NamedTuple):
    """Test case for dataset restriction."""

    entities: PartialCase
    relations: PartialCase


@pytest.fixture(ids=str)
def case(entity_case: PartialCase, relation_case: PartialCase) -> Case:
    """Fixture for test cases for dataset restriction."""
    return Case(entities=entity_case, relations=relation_case)


def test_restrict(dataset: Dataset, case: Case) -> None:
    """Test restricting a dataset."""
    # check case
    assert case.entities.max_ids <= dataset.num_entities
    assert case.relations.max_ids <= dataset.num_relations
    # apply restriction
    dataset_restricted = dataset.restrict(
        entities=case.entities.selection,
        relations=case.relations.selection,
        invert_entity_selection=case.entities.invert,
        invert_relation_selection=case.relations.invert,
    )
    # check monotonicity (in counts)
    assert dataset_restricted.num_entities <= case.entities.max_ids
    assert dataset_restricted.num_relations <= case.relations.max_ids
    # check factories
    for key, full in dataset.factory_dict.items():
        restricted = dataset_restricted.factory_dict[key]
        assert restricted.num_triples <= full.num_triples


def _make_dataset(testing: list[list[int]]) -> Dataset:
    """Make a small dataset with four entities and two relations."""
    training, testing_factory = (
        CoreTriplesFactory.create(torch.as_tensor(triples), num_entities=4, num_relations=2)
        for triples in ([[0, 0, 1], [1, 0, 2], [2, 1, 3], [3, 1, 0]], testing)
    )
    return EagerDataset(training=training, testing=testing_factory)


@pytest.mark.parametrize("kwargs", [{"entities": range(4)}, {"relations": [0]}], ids=str)
def test_restrict_eval_split_without_highest_id(kwargs: dict[str, Any]) -> None:
    """Test restriction when an evaluation split lacks the highest kept ID."""
    restricted = _make_dataset(testing=[[0, 0, 1]]).restrict(**kwargs)
    assert restricted.testing.mapped_triples.tolist() == [[0, 0, 1]]


def test_restrict_empty_eval_split() -> None:
    """Test restriction of a dataset with an empty evaluation split."""
    restricted = _make_dataset(testing=[[2, 1, 3]]).restrict(relations=[0])
    assert restricted.num_entities == 3
    assert restricted.testing.num_triples == 0
    assert restricted.restrict(entities=range(3)).testing.num_triples == 0


def test_restrict_without_training_triples() -> None:
    """Test a restriction that leaves no training triples."""
    restricted = _make_dataset(testing=[[0, 0, 1]]).restrict(entities=[0, 2])
    assert restricted.num_entities == 0
    assert restricted.testing.num_triples == 0
