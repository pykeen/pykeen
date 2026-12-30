"""Unit tests for triples factories."""

import itertools as itt
import logging
import pickle
import tempfile
import unittest
from collections.abc import Collection, Iterable, Mapping
from contextlib import nullcontext as does_not_raise
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from pykeen.datasets import Hetionet, Nations, SingleTabbedDataset, SplittingLazyDataset
from pykeen.datasets.nations import NATIONS_TRAIN_PATH
from pykeen.triples import CoreTriplesFactory, TriplesFactory, TriplesNumericLiteralsFactory, generation
from pykeen.triples.splitting import splitter_resolver
from pykeen.triples.triples_factory import (
    INVERSE_SUFFIX,
    AnyTriples,
    InvalidMappedTriplesShapeError,
    Labeling,
    _map_triples_elements_to_ids,
    get_mapped_triples,
    valid_triple_id_range,
)
from pykeen.triples.utils import (
    TRIPLES_DF_COLUMNS,
    InvalidRemappingLengthError,
    compute_compressed_adjacency_list,
    get_num_ids,
    load_triples,
)
from tests.constants import RESOURCES
from tests.utils import needs_packages

triples = np.array(
    [
        ["peter", "likes", "chocolate_cake"],
        ["chocolate_cake", "isA", "dish"],
        ["susan", "likes", "pizza"],
        ["peter", "likes", "susan"],
    ],
    dtype=str,
)

instance_mapped_triples = np.array(
    [
        [0, 0],
        [2, 1],
        [4, 1],
    ],
)

instance_labels = np.array(
    [
        np.array([1]),
        np.array([0, 4]),
        np.array([3]),
    ],
    dtype=object,
)

numeric_triples = np.array(
    [
        ["peter", "/lit/hasAge", "30"],
        ["peter", "/lit/hasHeight", "185"],
        ["peter", "/lit/hasChildren", "2"],
        ["susan", "/lit/hasAge", "28"],
        ["susan", "/lit/hasHeight", "170"],
    ],
    dtype=str,
)

# See https://github.com/pykeen/pykeen/pull/883
triples_with_nans = [
    ["netherlands", "militaryalliance", "uk"],
    ["egypt", "intergovorgs3", "usa"],
    ["jordan", "relbooktranslations", "nan"],
]


class TestTriplesFactory(unittest.TestCase):
    """Class for testing triples factories."""

    def setUp(self) -> None:
        """Instantiate test instance."""
        self.factory = Nations().training

    def test_automatic_incomplete_inverse_detection(self) -> None:
        """Test detecting that the triples contain inverses, warns about them, and filters them out."""
        # comment(mberr): from my pov this behavior is faulty: the triples factory is expected to say it contains
        # inverse relations, although the triples contained in it are not the same we would have when removing the
        # first triple, and passing use_inverse_triples=True.
        t = [
            ["e3", f"a.{INVERSE_SUFFIX}", "e10"],
            ["e1", "a", "e2"],
            ["e1", "a.", "e5"],
        ]
        triples = np.array(t, dtype=str)
        with patch("pykeen.triples.triples_factory.logger.warning") as warning:
            factory = TriplesFactory.from_labeled_triples(triples=triples)
            # check for warning
            warning.assert_called()
            # check for filtered triples
            assert factory.num_triples == 2

    def test_id_to_label(self) -> None:
        """Test ID-to-label conversion."""
        for label_to_id, id_to_label in [
            (self.factory.entity_to_id, self.factory.entity_id_to_label),
            (self.factory.relation_to_id, self.factory.relation_id_to_label),
        ]:
            for k in label_to_id:
                assert id_to_label[label_to_id[k]] == k
            for i in id_to_label:
                assert label_to_id[id_to_label[i]] == i

    def test_tensor_to_df(self) -> None:
        """Test tensor_to_df()."""
        # check correct translation
        labeled_triples = {tuple(row) for row in self.factory.triples.tolist()}
        tensor = self.factory.mapped_triples
        scores = torch.rand(tensor.shape[0])
        df = self.factory.tensor_to_df(tensor=tensor, scores=scores)
        re_labeled_triples = {tuple(row) for row in df[["head_label", "relation_label", "tail_label"]].values.tolist()}
        assert labeled_triples == re_labeled_triples

        # check column order
        assert tuple(df.columns) == (*TRIPLES_DF_COLUMNS, "scores")

    def _test_restriction(
        self,
        original_triples_factory: TriplesFactory,
        entity_restriction: Collection[str] | None,
        invert_entity_selection: bool | None,
        relation_restriction: Collection[str] | None,
        invert_relation_selection: bool | None,
    ) -> None:
        """Run the actual test for new_with_restriction."""
        # apply restriction
        restricted_triples_factory = original_triples_factory.new_with_restriction(
            entities=entity_restriction,
            relations=relation_restriction,
            invert_entity_selection=bool(invert_entity_selection),
            invert_relation_selection=bool(invert_relation_selection),
        )

        # check that the triples factory is returned as is, if and only if no restriction is to apply
        no_restriction_to_apply = entity_restriction is None and relation_restriction is None
        equal_factory_object = id(restricted_triples_factory) == id(original_triples_factory)
        assert no_restriction_to_apply == equal_factory_object

        # verify that the label-to-ID mapping has not been changed
        assert original_triples_factory.entity_to_id == restricted_triples_factory.entity_to_id
        assert original_triples_factory.relation_to_id == restricted_triples_factory.relation_to_id

        # verify that triples have been filtered
        if entity_restriction is not None:
            present_entities = set(restricted_triples_factory.triples[:, 0]).union(
                restricted_triples_factory.triples[:, 2]
            )
            expected_entities = (
                set(original_triples_factory.entity_id_to_label.values()).difference(entity_restriction)
                if invert_entity_selection
                else set(entity_restriction)
            )
            assert expected_entities.issuperset(present_entities)

        if relation_restriction is not None:
            present_relations = set(restricted_triples_factory.triples[:, 1])
            expected_relations = (
                set(original_triples_factory.relation_id_to_label.values())
                if invert_relation_selection
                else set(relation_restriction)
            )
            assert expected_relations.issuperset(present_relations)

    def test_new_with_restriction(self) -> None:
        """Test new_with_restriction()."""
        relation_restrictions = {
            "economicaid",
            "dependent",
        }
        entity_restrictions = {
            "brazil",
            "burma",
            "china",
        }
        original_triples_factory = Nations().training
        # Test different combinations of restrictions
        for (
            (entity_restriction, invert_entity_selection),
            (relation_restriction, invert_relation_selection),
        ) in itt.product(
            ((None, None), (entity_restrictions, False), (entity_restrictions, True)),
            ((None, None), (relation_restrictions, False), (relation_restrictions, True)),
        ):
            with self.subTest(
                entity_restriction=entity_restriction,
                invert_entity_selection=invert_entity_selection,
                relation_restriction=relation_restriction,
                invert_relation_selection=invert_relation_selection,
            ):
                self._test_restriction(
                    original_triples_factory=original_triples_factory,
                    entity_restriction=entity_restriction,
                    invert_entity_selection=invert_entity_selection,
                    relation_restriction=relation_restriction,
                    invert_relation_selection=invert_relation_selection,
                )

    def test_num_relations_preserved_with_inverse_triples(self) -> None:
        """Test that derived factories do not re-double the number of relations."""
        factory = Nations().training
        real_num_relations = factory.real_num_relations
        assert factory.num_relations == real_num_relations

        # drop a "middle" entity, so that condensing actually has to re-assign IDs
        mapped_triples = factory.mapped_triples
        mapped_triples = mapped_triples[(mapped_triples[:, 0] != 5) & (mapped_triples[:, 2] != 5)]
        derived = [
            factory.to_core_triples_factory(),
            factory.clone_and_exchange_triples(mapped_triples=mapped_triples).condense(),
        ]
        for derived_factory in derived:
            with self.subTest(derived=derived_factory.__class__.__name__):
                assert derived_factory.real_num_relations == real_num_relations
                assert derived_factory.num_relations == real_num_relations

    def test_fully_inductive_split_with_inverse_triples(self) -> None:
        """Test that a fully inductive split does not re-double the number of relations."""
        factory = Nations().training
        real_num_relations = factory.real_num_relations
        training, inference, *evaluation = factory.split_fully_inductive(random_state=0)
        for part in (training, inference):
            assert part.real_num_relations == real_num_relations
            assert part.num_relations == real_num_relations
        # inverse triples for evaluation are handled by the evaluation code
        for part in evaluation:
            assert part.num_relations == real_num_relations

    @needs_packages("wordcloud", "IPython")
    def test_entity_word_cloud(self) -> None:
        """Test word cloud generation."""
        wc = self.factory.entity_word_cloud(top=3)
        assert wc is not None

    @needs_packages("wordcloud", "IPython")
    def test_relation_word_cloud(self) -> None:
        """Test word cloud generation."""
        wc = self.factory.relation_word_cloud(top=3)
        assert wc is not None


class TestSplit(unittest.TestCase):
    """Test splitting."""

    triples_factory: TriplesFactory

    def setUp(self) -> None:
        """Set up the tests."""
        self.dataset = Nations()
        self.triples_factory = self.dataset.training
        assert self.triples_factory.num_triples == 1592

    def _test_invariants_shared(self, *factories: TriplesFactory, lossy: bool = False) -> None:
        # verify that the type got correctly promoted
        for factory in factories:
            assert type(factory) is type(self.triples_factory)
            # we only support inductive *entity* splits for now
            assert factory.num_relations == self.triples_factory.num_relations
            # verify that triple have been compacted
            assert valid_triple_id_range(
                factory.mapped_triples, num_entities=factory.num_entities, num_relations=factory.num_relations
            )
        # verify that no triple got lost
        total_num_triples = sum(t.num_triples for t in factories)
        if lossy:
            assert total_num_triples <= self.triples_factory.num_triples
        else:
            assert total_num_triples == self.triples_factory.num_triples

    def _test_invariants_transductive(
        self, training_triples_factory: TriplesFactory, *other_factories: TriplesFactory, lossy: bool = False
    ) -> None:
        """Test invariants for result of triples factory splitting."""
        # verify that all entities and relations are present in the training factory
        assert training_triples_factory.num_entities == self.triples_factory.num_entities

        all_factories = (training_triples_factory, *other_factories)
        self._test_invariants_shared(*all_factories, lossy=lossy)

        # verify that the label-to-id mappings match
        assert {id(factory.entity_to_id) for factory in all_factories} == {
            id(self.triples_factory.entity_to_id),
        }
        assert {id(factory.relation_to_id) for factory in all_factories} == {
            id(self.triples_factory.relation_to_id),
        }

    def test_split_tf(self) -> None:
        """Test splitting a factory."""
        cases: list[tuple[int, float | list[float]]] = [
            (2, 0.8),
            (2, [0.8]),
            (3, [0.80, 0.10]),
            (3, [0.80, 0.10, 0.10]),
        ]
        for (
            method,
            (n, ratios),
        ) in itt.product(splitter_resolver.options, cases):
            with self.subTest(method=method, ratios=ratios):
                factories_1 = self.triples_factory.split(ratios, method=method, random_state=0)
                assert n == len(factories_1)
                self._test_invariants_transductive(*factories_1)

                factories_2 = self.triples_factory.split(ratios, method=method, random_state=0)
                assert n == len(factories_2)
                self._test_invariants_transductive(*factories_2)

                self._compare_factories(factories_1, factories_2)

    def test_semi_inductive_split(self) -> None:
        """Test semi-inductive splitting."""
        cases: list[tuple[int, float | list[float]]] = [
            (2, 0.8),
            (2, [0.8]),
            (3, [0.80, 0.10]),
            (3, [0.80, 0.10, 0.10]),
        ]
        for n, ratios in cases:
            with self.subTest(ratios=ratios):
                factories_1 = self.triples_factory.split_semi_inductive(ratios, random_state=0)
                assert n == len(factories_1)
                self._test_invariants_transductive(*factories_1, lossy=True)
                # TODO: there are other invariants to check than for transductive splits

                # check for reproducibility, by splitting a second time with the same seed
                factories_2 = self.triples_factory.split_semi_inductive(ratios, random_state=0)
                self._compare_factories(factories_1, factories_2)

    def test_fully_inductive_split(self) -> None:
        """Test fully-inductive splitting."""
        cases: list[tuple[int, float, float | list[float]]] = [
            (3, 0.5, 0.8),
            (3, 0.5, [0.8]),
            (4, 0.6, [0.80, 0.10]),
            (4, 0.4, [0.80, 0.10, 0.10]),
        ]
        for n, entity_split, triple_ratios in cases:
            with self.subTest(entity_split=entity_split, triple_ratios=triple_ratios):
                factories_1 = self.triples_factory.split_fully_inductive(
                    entity_split_train_ratio=entity_split, evaluation_triples_ratios=triple_ratios, random_state=0
                )
                assert n == len(factories_1)
                # in the fully inductive setting, we have two separate graphs, with all but the training factory
                # in the inference graph.
                self._test_invariants_shared(*factories_1[1:], lossy=True)
                # TODO: there are other invariants to check than for transductive splits

                # check for reproducibility, by splitting a second time with the same seed
                factories_2 = self.triples_factory.split_fully_inductive(
                    entity_split_train_ratio=entity_split, evaluation_triples_ratios=triple_ratios, random_state=0
                )
                self._compare_factories(factories_1, factories_2)

    def test_random_dataset_split_reproducible(self) -> None:
        """Test that splitting a single-file dataset with a fixed random state is reproducible."""

        class MockSingleTabbedDataset(SingleTabbedDataset):
            def __init__(self, random_state: int = 0, **kwargs: Any) -> None:
                super().__init__(url=NATIONS_TRAIN_PATH.as_uri(), random_state=random_state, **kwargs)

        dataset_classes: list[type[SplittingLazyDataset]] = [MockSingleTabbedDataset]
        hetionet_path = Hetionet(eager=False)._get_path()
        if hetionet_path is not None and hetionet_path.is_file():
            dataset_classes.append(Hetionet)

        for cls in dataset_classes:
            with self.subTest(name=cls.__name__):
                ds1 = cls(random_state=0)
                ds2 = cls(random_state=0)
                if ds1.validation is None or ds2.validation is None:
                    self.fail(msg=f"missing validation for {cls.__name__}")
                self._compare_factories(
                    (ds1.training, ds1.testing, ds1.validation),
                    (ds2.training, ds2.testing, ds2.validation),
                    msg=f"Failed on {ds1.__class__.__name__}",
                )

    def _compare_factories(
        self,
        factories_1: Iterable[CoreTriplesFactory],
        factories_2: Iterable[CoreTriplesFactory],
        msg: str | None = None,
    ) -> None:
        for factory_1, factory_2 in zip(factories_1, factories_2, strict=False):
            triples_1 = factory_1.mapped_triples
            triples_2 = factory_2.mapped_triples
            assert torch.equal(triples_1, triples_2), msg


class TestLiterals(unittest.TestCase):
    """Class for testing utils for processing numeric literals.tsv."""

    def test_triples(self) -> None:
        """Test properties of the triples factory."""
        triples_factory = TriplesFactory.from_labeled_triples(triples=triples)
        assert set(range(triples_factory.num_entities)) == set(triples_factory.entity_to_id.values())
        assert set(range(triples_factory.num_relations)) == set(triples_factory.relation_to_id.values())
        assert (
            _map_triples_elements_to_ids(
                triples=triples,
                entity_to_id=triples_factory.entity_to_id,
                relation_to_id=triples_factory.relation_to_id,
            )
            == triples_factory.mapped_triples
        ).all()

    def test_map_triples_unseen_entities(self) -> None:
        """Test that unseen entities appearing in both head and tail are counted once."""
        train_triples = np.array(
            [["a", "rel", "b"], ["b", "rel", "c"]],
            dtype=str,
        )
        factory = TriplesFactory.from_labeled_triples(triples=train_triples)

        # "unseen" appears as head in one triple and as tail in another — must count as 1 unique entity
        # "unseen2" appears only as head — 1 unique entity
        # total: 2 unique unseen entities across 3 filtered triples, 1 known triple passes through
        test_triples = np.array(
            [
                ["unseen", "rel", "b"],
                ["a", "rel", "unseen"],
                ["unseen2", "rel", "b"],
                ["a", "rel", "b"],
            ],
            dtype=str,
        )

        with self.assertLogs("pykeen.triples.triples_factory", level="WARNING") as log:
            result = _map_triples_elements_to_ids(
                triples=test_triples,
                entity_to_id=factory.entity_to_id,
                relation_to_id=factory.relation_to_id,
            )

        assert result.shape[0] == 1, "only the fully known triple should pass through"
        assert log.output == [
            (
                "WARNING:pykeen.triples.triples_factory:"
                "You're trying to map 3 triples with 2 entities "
                "(2 as head, 1 as tail) and 0 relations"
                " that are not in the training set. 3 of 4 triples"
                " will be excluded from the mapping."
            )
        ]

    def test_inverse_triples(self) -> None:
        """Test that the right number of entities and triples exist after inverting them."""
        triples_factory = TriplesFactory.from_labeled_triples(triples=triples)
        assert triples_factory.num_relations == 2
        assert set(range(triples_factory.num_entities)) == set(triples_factory.entity_to_id.values()), (
            "wrong number entities"
        )
        assert set(range(triples_factory.real_num_relations)) == set(triples_factory.relation_to_id.values()), (
            "wrong number relations"
        )

        relations = set(triples[:, 1])
        entities = set(triples[:, 0]).union(triples[:, 2])
        assert len(entities) == triples_factory.num_entities, "wrong number entities"
        assert len(relations) == 2, "Wrong number of relations in set"
        assert len(relations) == triples_factory.num_relations, "Wrong number of relations in factory"

    def test_metadata(self) -> None:
        """Test metadata passing for triples factories."""
        t = Nations().training
        assert t.metadata == {"path": NATIONS_TRAIN_PATH}

        entities = ["poland", "ussr"]
        x = t.new_with_restriction(entities=entities)
        entities_ids = t.entities_to_ids(entities=entities)
        assert x.metadata == {"path": NATIONS_TRAIN_PATH, "entity_restriction": entities_ids}

        relations = ["negativebehavior"]
        v = t.new_with_restriction(relations=relations)
        relations_ids = t.relations_to_ids(relations=relations)
        assert v.metadata == {"path": NATIONS_TRAIN_PATH, "relation_restriction": relations_ids}

        w = t.clone_and_exchange_triples(t.mapped_triples[0:5], keep_metadata=False)
        assert isinstance(w, TriplesFactory)
        assert w.metadata == {}

        y, z = t.split()
        assert y.metadata == {"path": NATIONS_TRAIN_PATH}
        assert z.metadata == {"path": NATIONS_TRAIN_PATH}

    def test_triples_numeric_literals_factory_split(self) -> None:
        """Test splitting a TriplesNumericLiteralsFactory object."""
        # Slightly larger number of triples to guarantee split can find coverage of all entities and relations.
        triples_larger = np.array(
            [
                ["peter", "likes", "chocolate_cake"],
                ["chocolate_cake", "isA", "dish"],
                ["susan", "likes", "chocolate_cake"],
                ["susan", "likes", "pizza"],
                ["peter", "likes", "susan"],
                ["peter", "isA", "person"],
                ["susan", "isA", "person"],
            ],
            dtype=str,
        )

        triples_numeric_literal_factory = TriplesNumericLiteralsFactory.from_labeled_triples(
            triples=triples_larger,
            numeric_triples=numeric_triples,
        )

        left, right = triples_numeric_literal_factory.split()

        assert isinstance(left, TriplesNumericLiteralsFactory)
        assert isinstance(right, TriplesNumericLiteralsFactory)

        assert (left.numeric_literals == triples_numeric_literal_factory.numeric_literals).all()
        assert (right.numeric_literals == triples_numeric_literal_factory.numeric_literals).all()


class TestUtils(unittest.TestCase):
    """Test triples utilities."""

    def test_load_triples_remapped(self) -> None:
        """Test loading a triples file where the columns must be remapped."""
        path = RESOURCES.joinpath("test_remap.tsv")

        with pytest.raises(InvalidRemappingLengthError):
            load_triples(path, column_remapping=[1, 2])

        _triples = load_triples(path, column_remapping=[0, 2, 1])
        assert _triples.tolist() == [["a", "r1", "b"], ["b", "r2", "c"]]

    def test_load_triples_with_nans(self) -> None:
        """Test loading triples that have a ``nan`` string.

        .. seealso::

            https://github.com/pykeen/pykeen/pull/883
        """
        path = RESOURCES.joinpath("test_nans.tsv")
        expected_triples = [
            ["netherlands", "militaryalliance", "uk"],
            ["egypt", "intergovorgs3", "usa"],
            ["jordan", "relbooktranslations", "nan"],
        ]
        _triples = load_triples(path).tolist()
        assert expected_triples == _triples

    def test_labeled_binary(self) -> None:
        """Test binary i/o on labeled triples factory."""
        tf1 = Nations().training
        self.assert_binary_io(tf1, TriplesFactory)

    def test_core_binary(self) -> None:
        """Test binary i/o on core triples factory."""
        tf1 = Nations().training.to_core_triples_factory()
        self.assert_binary_io(tf1, CoreTriplesFactory)

    def test_binary_legacy_inverse_flag(self) -> None:
        """Test that binary files written with the (removed) inverse triples flag can still be loaded."""
        for tf1 in (Nations().training, Nations().training.to_core_triples_factory()):
            with self.subTest(cls=tf1.__class__.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                tf1.to_path_binary(path)
                # emulate the state as written by an older PyKEEN
                base_path = path.joinpath(tf1.base_file_name)
                state = torch.load(base_path, weights_only=False)
                torch.save(state, base_path)
                tf2 = tf1.__class__.from_path_binary(path)
                self.assert_tf_equal(tf1, tf2)

    def test_pickle_roundtrip(self) -> None:
        """Test that a triples factory survives being pickled."""
        tf1 = Nations().training
        tf2 = pickle.loads(pickle.dumps(tf1))  # noqa: S301
        self.assert_tf_equal(tf1, tf2)
        assert tf2.num_relations == tf1.num_relations
        assert tf2.real_num_relations == tf1.real_num_relations

    def test_unpickle_legacy_state(self) -> None:
        """Test that states pickled before num_relations & co. became properties still load."""
        tf1 = Nations().training
        # the inverse triples flag was stored as a plain attribute first, and then behind a property
        for key in ("create_inverse_triples", "_create_inverse_triples"):
            with self.subTest(key=key):
                # emulate the instance state as written by an older PyKEEN
                state = dict(tf1.__dict__)
                state["num_relations"] = tf1.num_relations
                state[key] = True

                tf2 = tf1.__class__.__new__(tf1.__class__)
                tf2.__setstate__(state)
                self.assert_tf_equal(tf1, tf2)
                assert tf2.num_relations == tf1.num_relations
                # the stale copies must not linger
                assert "num_relations" not in tf2.__dict__
                assert key not in tf2.__dict__

    def assert_binary_io(self, tf: CoreTriplesFactory, tf_cls: type[CoreTriplesFactory]) -> None:
        """Check the triples factory can be written and reloaded properly."""
        assert isinstance(tf, tf_cls)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            # serialize
            tf.to_path_binary(path)
            # de-serialize
            tf2 = tf_cls.from_path_binary(path)
            # check for equality
            self.assert_tf_equal(tf, tf2)

    def assert_tf_equal(self, tf1: CoreTriplesFactory, tf2: CoreTriplesFactory) -> None:
        """Check two triples factories have all of the same stuff."""
        # TODO: this could be (Core)TriplesFactory.__equal__
        assert type(tf1) is type(tf2)
        if isinstance(tf1, TriplesFactory) and isinstance(tf2, TriplesFactory):
            assert tf1.entity_labeling == tf2.entity_labeling
            assert tf1.relation_labeling == tf2.relation_labeling
        assert tf1.metadata == tf2.metadata
        assert tf1.num_entities == tf2.num_entities
        assert tf1.num_relations == tf2.num_relations
        assert tf1.mapped_triples.detach().cpu().numpy().tolist() == tf2.mapped_triples.detach().cpu().numpy().tolist()


# cf. https://docs.pytest.org/en/7.1.x/example/parametrize.html#parametrizing-conditional-raising
@pytest.mark.parametrize(
    ("dtype", "size", "expectation"),
    [
        # wrong ndim
        (torch.long, (3,), pytest.raises(InvalidMappedTriplesShapeError)),
        # wrong last dim
        (torch.long, (3, 11), pytest.raises(InvalidMappedTriplesShapeError)),
        # wrong dtype: float
        (torch.float, (11, 3), pytest.raises(TypeError)),
        # wrong dtype: complex
        (torch.cfloat, (11, 3), pytest.raises(TypeError)),
        # correct
        (torch.long, (11, 3), does_not_raise()),
        (torch.long, (0, 3), does_not_raise()),
        (torch.uint8, (11, 3), does_not_raise()),
        (torch.bool, (11, 3), does_not_raise()),
    ],
)
def test_core_triples_factory_error_handling(dtype: torch.dtype, size: tuple[int, ...], expectation: Any) -> None:
    """Test error handling in init method of CoreTriplesFactory."""
    max_id_upper_bound = 33
    with expectation:
        CoreTriplesFactory(
            mapped_triples=torch.randint(max_id_upper_bound, size=size).to(dtype=dtype),
            num_entities=max_id_upper_bound,
            num_relations=max_id_upper_bound,
        )


def _iter_get_mapped_triples_inputs() -> Iterable[tuple[AnyTriples | None, Mapping[str, Any]]]:
    """Iterate valid test inputs for get_mapped_triples."""
    factory = Nations().training
    # >>> positional argument
    # mapped_triples
    yield factory.mapped_triples, {}
    # triples factory
    yield factory, {}
    # labeled triples + factory
    labeled = [("brazil", "accusation", "burma"), ("brazil", "accusation", "uk")]
    # single labeled triple
    yield labeled[0], {"factory": factory}
    # multiple labeled triples as list
    yield labeled, {"factory": factory}
    # multiple labeled triples as array
    yield np.asarray(labeled), {"factory": factory}
    # >>> keyword only
    yield None, {"mapped_triples": factory.mapped_triples}
    yield None, {"factory": factory}
    yield None, {"triples": labeled, "factory": factory}
    yield None, {"triples": np.asarray(labeled), "factory": factory}


@pytest.mark.parametrize(("x", "inputs"), list(_iter_get_mapped_triples_inputs()))
def test_get_mapped_triples(x: AnyTriples | None, inputs: Mapping[str, Any]) -> None:
    """Test get_mapped_triples."""
    mapped_triples = get_mapped_triples(x, **inputs)
    assert torch.is_tensor(mapped_triples)
    assert mapped_triples.dtype == torch.long
    assert mapped_triples.ndim == 2
    assert mapped_triples.shape[-1] == 3


@pytest.fixture
def tf_one_hole() -> CoreTriplesFactory:
    """Create a condensable triples factory."""
    # create (already condensed) triples factory
    tf = generation.generate_triples_factory(random_state=42)
    # remove all triples with entity or relation ID 0
    keep_mask = (tf.mapped_triples != 0).all(dim=-1)
    tf.mapped_triples = tf.mapped_triples[keep_mask]
    return tf


@pytest.mark.parametrize(("entities", "relations"), list(itt.product((False, True), repeat=2)))
def test_condense(tf_one_hole: CoreTriplesFactory, entities: bool, relations: bool) -> None:
    """Test condensation."""
    tf_new = tf_one_hole.condense(entities=entities, relations=relations)
    expected_num_entities = tf_one_hole.num_entities - 1 if entities else tf_one_hole.num_entities
    assert tf_new.num_entities == expected_num_entities
    expected_num_relations = tf_one_hole.num_relations - 1 if relations else tf_one_hole.num_relations
    assert tf_new.num_relations == expected_num_relations


_LABELED_TRIPLES = np.array([["a", "r", "b"], ["b", "s", "c"]], dtype=str)


_ENTITY = r"entity-to-ID mapping"
_RELATION = r"relation-to-ID mapping"


@pytest.mark.parametrize("compact_id", [False, True])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # non-injective mappings report the *original* IDs, also with compaction
        ({"entity_to_id": {"a": 0, "b": 0, "c": 1}}, _ENTITY + r" is not injective.*0: \['a', 'b'\]"),
        ({"relation_to_id": {"r": 3, "s": 3}}, _RELATION + r" is not injective.*3: \['r', 's'\]"),
        # negative IDs
        ({"entity_to_id": {"a": 0, "b": -1, "c": 1}}, _ENTITY + r" have to be non-negative.*'b', -1"),
        ({"relation_to_id": {"r": 0, "s": -2}}, _RELATION + r" have to be non-negative.*'s', -2"),
        # non-integer IDs
        ({"entity_to_id": {"a": 0, "b": 1.5, "c": 1}}, _ENTITY + r" have to be integers.*'b', 1\.5"),
        ({"entity_to_id": {"a": 0, "b": 2.0, "c": 1}}, _ENTITY + r" have to be integers.*'b', 2\.0"),
        ({"entity_to_id": {"a": "0", "b": "1", "c": "2"}}, _ENTITY + r" have to be integers.*'a', '0'"),
        ({"relation_to_id": {"r": "0", "s": "1"}}, _RELATION + r" have to be integers.*'r', '0'"),
        ({"entity_to_id": {"a": False, "b": True, "c": 2}}, _ENTITY + r" have to be integers.*'a', False"),
        ({"relation_to_id": {"r": np.bool_(True), "s": 1}}, _RELATION + r" have to be integers.*'r'"),
    ],
)
def test_invalid_label_to_id(
    kwargs: dict[str, Any], match: str, compact_id: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Test that invalid user-provided label-to-ID mappings are rejected before compaction and mapping."""
    with (
        caplog.at_level(logging.WARNING, logger="pykeen.triples.triples_factory"),
        pytest.raises(ValueError, match=match),
    ):
        TriplesFactory.from_labeled_triples(triples=_LABELED_TRIPLES, compact_id=compact_id, **kwargs)
    # no misleading warnings (e.g., about unmappable triples) before the error
    assert not caplog.records


def test_non_injective_labeling_truncated_message() -> None:
    """Test that the error message for many collisions is truncated."""
    with pytest.raises(ValueError, match=r"100 ID\(s\) shared.*\.\.\. \(95 more\)"):
        Labeling(name="entity", label_to_id={f"{prefix}{i}": i for i in range(100) for prefix in "xy"})


def test_non_injective_labeling_message_bounded() -> None:
    """Test that the error message stays short when many labels share a single ID."""
    with pytest.raises(ValueError, match=r"1 ID\(s\) shared.*\.\.\. \(99995 more\)") as exc_info:
        Labeling(name="entity", label_to_id={f"x{i}": 0 for i in range(100_000)})
    assert len(str(exc_info.value)) < 500


@pytest.mark.parametrize("compact_id", [False, True])
def test_non_contiguous_label_to_id(compact_id: bool) -> None:
    """Test that valid, but non-contiguous, label-to-ID mappings are accepted."""
    entity_to_id: dict[str, Any] = {"a": 0, "b": 7, "c": np.int64(3)}
    relation_to_id = {"r": 5, "s": 1}
    tf = TriplesFactory.from_labeled_triples(
        triples=_LABELED_TRIPLES, entity_to_id=entity_to_id, relation_to_id=relation_to_id, compact_id=compact_id
    )
    if compact_id:
        assert tf.entity_to_id == {"a": 0, "b": 2, "c": 1}
        assert tf.relation_to_id == {"r": 1, "s": 0}
        assert tf.num_entities == 3
        assert tf.num_relations == 2
    else:
        assert tf.entity_to_id == entity_to_id
        assert tf.relation_to_id == relation_to_id
        assert tf.entity_id_to_label == {0: "a", 7: "b", 3: "c"}
        assert tf.num_entities == 8
        assert tf.num_relations == 6
    # the triples are mapped consistently with the (possibly compacted) mappings
    assert {tuple(t) for t in tf.triples.tolist()} == {tuple(t) for t in _LABELED_TRIPLES.tolist()}


def _compute_compressed_adjacency_list_reference(
    mapped_triples: torch.Tensor, num_entities: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the compressed adjacency list with a simple loop, cf. :func:`compute_compressed_adjacency_list`."""
    num_vertices = num_entities or get_num_ids(mapped_triples[:, [0, 2]])
    adj_lists: list[list[tuple[int, int]]] = [[] for _ in range(num_vertices)]
    for i, (s, _, o) in enumerate(mapped_triples.tolist()):
        adj_lists[s].append((i, o))
        adj_lists[o].append((i, s))
    degrees = torch.tensor([len(a) for a in adj_lists], dtype=torch.long)
    offset = torch.empty(num_vertices, dtype=torch.long)
    offset[0] = 0
    offset[1:] = torch.cumsum(degrees, dim=0)[:-1]
    compressed_adj_lists = torch.as_tensor([entry for a in adj_lists for entry in a], dtype=torch.long)
    return degrees, offset, compressed_adj_lists


@pytest.mark.parametrize(
    ("seed", "num_entities", "num_triples", "explicit_num_entities"),
    [(0, 5, 30, False), (1, 50, 100, False), (2, 50, 100, True), (3, 200, 50, False), (4, 1, 3, False)],
)
def test_compute_compressed_adjacency_list(
    seed: int, num_entities: int, num_triples: int, explicit_num_entities: bool
) -> None:
    """Test the compressed adjacency list against a simple reference implementation."""
    generator = torch.Generator().manual_seed(seed)
    mapped_triples = torch.randint(num_entities, size=(num_triples, 3), generator=generator)
    # add self-loops and duplicates; isolated vertices occur due to the sparsity for larger num_entities
    mapped_triples[::4, 2] = mapped_triples[::4, 0]
    mapped_triples = torch.cat([mapped_triples, mapped_triples[::3]])
    kwargs = {"num_entities": num_entities + 3} if explicit_num_entities else {}
    for actual, expected in zip(
        compute_compressed_adjacency_list(mapped_triples=mapped_triples, **kwargs),
        _compute_compressed_adjacency_list_reference(mapped_triples=mapped_triples, **kwargs),
        strict=True,
    ):
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (), (5,), (4, 3)])
def test_get_num_ids_torch_numpy_consistent(shape: tuple[int, ...]) -> None:
    """Test that `get_num_ids` agrees on torch tensors and numpy arrays, and returns zero for empty input."""
    array = np.asarray(np.random.default_rng(42).integers(0, 10, size=shape))
    num_ids = get_num_ids(array)
    assert num_ids == get_num_ids(torch.as_tensor(array))
    assert isinstance(num_ids, int)
    assert num_ids == (int(array.max()) + 1 if array.size else 0)
