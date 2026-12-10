"""Test the PyKEEN pipeline function."""

import itertools
import pathlib
import tempfile
import unittest
from typing import ClassVar
from unittest import mock

import pytest
import torch

import pykeen.regularizers
from pykeen.datasets import EagerDataset, Nations
from pykeen.datasets.mocks import create_inductive_dataset
from pykeen.evaluation import Evaluator
from pykeen.losses import BCEAfterSigmoidLoss, Loss, MarginRankingLoss, NSSALoss
from pykeen.models import ERModel, FixedModel, Model
from pykeen.models.resolve import DimensionError, make_model, make_model_cls
from pykeen.nn.modules import TransEInteraction
from pykeen.nn.representation import Embedding
from pykeen.pipeline import PipelineResult, ResolutionResult, TrainResult, pipeline, resolve_pipeline
from pykeen.pipeline.api import replicate_pipeline_from_config
from pykeen.regularizers import NoRegularizer
from pykeen.sampling.negative_sampler import NegativeSampler
from pykeen.stoppers import Stopper
from pykeen.training import SLCWATrainingLoop, TrainingLoop
from pykeen.triples.generation import generate_triples_factory
from pykeen.triples.triples_factory import CoreTriplesFactory, TriplesFactory
from pykeen.utils import resolve_device

from .utils import needs_packages


class TestPipelineTriples(unittest.TestCase):
    """Test applying the pipeline to triples factories."""

    def setUp(self) -> None:
        """Prepare the training, testing, and validation triples factories."""
        self.base_tf = generate_triples_factory(
            num_entities=50,
            num_relations=9,
            num_triples=500,
        )
        self.training, self.testing, self.validation = self.base_tf.split([0.8, 0.1, 0.1])

    def test_unlabeled_triples(self):
        """Test running the pipeline on unlabeled triples factories."""
        _ = pipeline(
            training=self.training,
            testing=self.testing,
            validation=self.validation,
            model="TransE",
            training_kwargs={"num_epochs": 1, "use_tqdm": False},
            evaluation_kwargs={"use_tqdm": False},
        )

    def test_eager_unlabeled_dataset(self):
        """Test running the pipeline on unlabeled triples factories in a dataset."""
        dataset = EagerDataset(
            training=self.training,
            testing=self.testing,
            validation=self.validation,
        )
        _ = pipeline(
            dataset=dataset,
            model="TransE",
            training_kwargs={"num_epochs": 1, "use_tqdm": False},
            evaluation_kwargs={"use_tqdm": False},
        )

    def test_interaction_instance_missing_dimensions(self):
        """Test when a dimension is missing."""
        with pytest.raises(DimensionError) as exc:
            make_model_cls(
                dimensions={},  # missing "d"
                interaction=TransEInteraction(p=2),
            )
        assert isinstance(exc.value, DimensionError)
        assert {"d"} == exc.value.expected
        assert set() == exc.value.given
        assert str(exc.value) == "Expected dimensions dictionary with keys {'d'} but got keys set()"

    def test_interaction_instance_builder(self):
        """Test resolving an interaction model instance."""
        model = make_model(
            dimensions={"d": 3},
            interaction=TransEInteraction,
            interaction_kwargs={"p": 2},
            triples_factory=self.training,
        )
        assert isinstance(model, ERModel)
        assert isinstance(model.interaction, TransEInteraction)
        assert model.interaction.p == 2
        _ = pipeline(
            training=self.training,
            testing=self.testing,
            validation=self.validation,
            model=model,
            training_kwargs={"num_epochs": 1, "use_tqdm": False},
            evaluation_kwargs={"use_tqdm": False},
            random_seed=0,
        )

    def test_interaction_builder(self):
        """Test resolving an interaction model."""
        model_cls = make_model_cls({"d": 3}, TransEInteraction(p=2))
        self._help_test_interaction_resolver(model_cls)

    def test_interaction_resolver_cls(self):
        """Test resolving the interaction function."""
        model_cls = make_model_cls({"d": 3}, TransEInteraction, {"p": 2})
        self._help_test_interaction_resolver(model_cls)

    def test_interaction_resolver_lookup(self):
        """Test resolving the interaction function."""
        model_cls = make_model_cls({"d": 3}, "TransE", {"p": 2})
        self._help_test_interaction_resolver(model_cls)

    def test_interaction_builder_save(self):
        """Test saving and loading a model whose class was created by make_model_cls (cf. #1145)."""
        model_cls = make_model_cls({"d": 3}, "TransE", {"p": 2})
        result = pipeline(
            training=self.training,
            testing=self.testing,
            validation=self.validation,
            model=model_cls,
            training_kwargs={"num_epochs": 1, "use_tqdm": False},
            evaluation_kwargs={"use_tqdm": False},
            random_seed=0,
        )
        batch = self.training.mapped_triples[:4]
        with tempfile.TemporaryDirectory() as directory:
            result.save_to_directory(directory)
            loaded = torch.load(pathlib.Path(directory, "trained_model.pkl"), weights_only=False)
        assert isinstance(loaded, ERModel)
        assert isinstance(loaded.interaction, TransEInteraction)
        assert loaded.interaction.p == 2
        # the re-created class shares the (restored) interaction instance with the model
        assert type(loaded)._interaction is loaded.interaction
        assert torch.allclose(loaded.score_hrt(batch), result.model.score_hrt(batch))

    def _help_test_interaction_resolver(self, model_cls):
        assert issubclass(model_cls, ERModel)
        assert isinstance(model_cls._interaction, TransEInteraction)
        assert model_cls._interaction.p == 2
        _ = pipeline(
            training=self.training,
            testing=self.testing,
            validation=self.validation,
            model=model_cls,
            training_kwargs={"num_epochs": 1, "use_tqdm": False},
            evaluation_kwargs={"use_tqdm": False},
            random_seed=0,
        )

    def test_custom_training_loop(self):
        """Test providing a custom training loop."""
        losses = []

        class ModifiedTrainingLoop(SLCWATrainingLoop):
            """A wrapper around SLCWA training loop which remembers batch losses."""

            def _forward_pass(self, *args, **kwargs):
                loss = super()._forward_pass(*args, **kwargs)
                losses.append(loss)
                return loss

        _ = pipeline(
            training=self.training,
            testing=self.testing,
            validation=self.validation,
            training_loop=ModifiedTrainingLoop,
            model="TransE",
            training_kwargs={"num_epochs": 1, "use_tqdm": False},
            evaluation_kwargs={"use_tqdm": False},
            random_seed=0,
        )

        # empty lists are falsy
        assert losses

    @needs_packages("matplotlib", "seaborn")
    def test_plot(self):
        """Test plotting."""
        result = pipeline(dataset="nations", model="transe", training_kwargs={"num_epochs": 0})
        fig, axes = result.plot()
        assert fig is not None
        assert axes is not None

    def test_with_evaluation_loop_callback(self):
        """Smoke-Test for running pipeline with evaluation loop callback."""
        dataset = Nations()
        result = pipeline(
            dataset=dataset,
            model="mure",
            training_kwargs={
                "num_epochs": 2,
                "callbacks": "evaluation-loop",
                "callbacks_kwargs": {
                    "frequency": 1,
                    "prefix": "validation",
                    "factory": dataset.validation,
                    "additional_filter_triples": dataset.training,
                },
            },
        )
        assert result is not None


class TestPipelineReplicate(unittest.TestCase):
    """Test the replication with pipeline."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir_path = pathlib.Path(self.tmp_dir.name)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_replicate_pipeline_from_config(self):
        """Test replication from config."""
        replicate_pipeline_from_config(
            config={
                "metadata": {},
                "pipeline": {
                    "dataset": "nations",
                    "model": "transe",
                },
                "results": {
                    "best": {"hits_at_k": {"10": 0.538}, "mean_rank": 163},
                },
            },
            directory=self.tmp_dir_path,
            replicates=1,
        )


class TestPipelineCheckpoints(unittest.TestCase):
    """Test the pipeline with checkpoints."""

    def setUp(self) -> None:
        """Set up a shared result as standard to compare to."""
        self.random_seed = 123
        self.model = "TransE"
        self.dataset = "nations"
        self.checkpoint_name = "PyKEEN_training_loop_test_checkpoint.pt"
        self.temporary_directory = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        """Tear down the test case."""
        self.temporary_directory.cleanup()

    def test_pipeline_resumption(self):
        """Test whether the resumed LCWA pipeline creates the same results as the one shot pipeline."""
        self._test_pipeline_x_resumption(training_loop_type="LCWA")

    def test_pipeline_slcwa_resumption(self):
        """Test whether the resumed sLCWA pipeline creates the same results as the one shot pipeline."""
        self._test_pipeline_x_resumption(training_loop_type="sLCWA")

    def _test_pipeline_x_resumption(self, training_loop_type: str):
        """Test whether the resumed pipeline creates the same results as the one shot pipeline."""
        # As the resumption capability currently is a function of the training loop, more thorough tests can be found
        # in the test_training.py unit tests. In the tests below the handling of training loop checkpoints by the
        # pipeline is checked.
        # pinned to cpu: exact loss reproducibility across separate runs relies on deterministic floating-point
        # reduction order, which accelerator backends (cuda, mps) do not guarantee.
        device = "cpu"
        # the interrupted run checkpoints after the first epoch; the resumed run has to continue for the second
        num_epochs = 2

        result_standard = pipeline(
            model=self.model,
            dataset=self.dataset,
            training_loop=training_loop_type,
            training_kwargs={"num_epochs": num_epochs, "use_tqdm": False, "use_tqdm_batch": False},
            random_seed=self.random_seed,
            device=device,
        )

        # Set up a shared result that runs two pipelines that should replicate the results of the standard pipeline.
        _ = pipeline(
            model=self.model,
            dataset=self.dataset,
            training_loop=training_loop_type,
            training_kwargs={
                "num_epochs": num_epochs // 2,
                "use_tqdm": False,
                "use_tqdm_batch": False,
                "checkpoint_name": self.checkpoint_name,
                "checkpoint_directory": self.temporary_directory.name,
                "checkpoint_frequency": 0,
            },
            random_seed=self.random_seed,
            device=device,
        )

        # Resume the previous pipeline
        result_split = pipeline(
            model=self.model,
            dataset=self.dataset,
            training_loop=training_loop_type,
            training_kwargs={
                "num_epochs": num_epochs,
                "use_tqdm": False,
                "use_tqdm_batch": False,
                "checkpoint_name": self.checkpoint_name,
                "checkpoint_directory": self.temporary_directory.name,
                "checkpoint_frequency": 0,
            },
            device=device,
        )
        assert result_standard.losses == result_split.losses


class TestAttributes(unittest.TestCase):
    """Test that the keywords given to the pipeline make it through."""

    def test_specify_regularizer(self):
        """Test a pipeline that uses a regularizer."""
        for regularizer, cls in [
            (None, None),
            ("no", pykeen.regularizers.NoRegularizer),
            (NoRegularizer, pykeen.regularizers.NoRegularizer),
            ("powersum", pykeen.regularizers.PowerSumRegularizer),
            ("lp", pykeen.regularizers.LpRegularizer),
        ]:
            with self.subTest(regularizer=regularizer):
                pipeline_result = pipeline(
                    model="TransE",
                    dataset="Nations",
                    regularizer=regularizer,
                    training_kwargs={"num_epochs": 1},
                )
                assert isinstance(pipeline_result, PipelineResult)
                assert isinstance(pipeline_result.model, Model)
                for r in itertools.chain(
                    pipeline_result.model.entity_representations, pipeline_result.model.relation_representations
                ):
                    if isinstance(r, Embedding):
                        if cls is None:
                            assert r.regularizer is None
                        else:
                            assert isinstance(r.regularizer, cls)


class TestPipelineEvaluationFiltering(unittest.TestCase):
    """Test filtering of triples during evaluation using the pipeline."""

    device: ClassVar[torch.device]
    dataset: ClassVar[Nations]
    model: ClassVar[FixedModel]

    @classmethod
    def setUpClass(cls):
        """Set up a shared result."""
        cls.device = resolve_device("cuda")
        cls.dataset = Nations()

        cls.model = FixedModel(triples_factory=cls.dataset.training)

        # The MockModel gives the highest score to the highest entity id
        max_score = cls.dataset.num_entities - 1

        # The test triples are created to yield the third highest score on both head and tail prediction
        cls.dataset.testing.mapped_triples = torch.tensor([[max_score - 2, 0, max_score - 2]])

        # Write new mapped triples to the model, since the model's triples will be used to filter
        # These triples are created to yield the highest score on both head and tail prediction for the
        # test triple at hand
        cls.dataset.training.mapped_triples = torch.tensor(
            [
                [max_score - 2, 0, max_score],
                [max_score, 0, max_score - 2],
            ],
        )

        assert cls.dataset.validation is not None
        # The validation triples are created to yield the second highest score on both head and tail prediction for the
        # test triple at hand
        cls.dataset.validation.mapped_triples = torch.tensor(
            [
                [max_score - 2, 0, max_score - 1],
                [max_score - 1, 0, max_score - 2],
            ],
        )

    def test_pipeline_evaluation_filtering_without_validation_triples(self):
        """Test if the evaluator's triple filtering works as expected using the pipeline."""
        results = pipeline(
            model=self.model,
            dataset=self.dataset,
            training_loop_kwargs={"automatic_memory_optimization": False},
            training_kwargs={"num_epochs": 0, "use_tqdm": False},
            evaluator_kwargs={"filtered": True},
            evaluation_kwargs={"use_tqdm": False},
            device=self.device,
            random_seed=42,
            filter_validation_when_testing=False,
        )
        assert results.metric_results.get_metric("mr") == 2, "The rank should equal 2"

    def test_pipeline_evaluation_filtering_with_validation_triples(self):
        """Test if the evaluator's triple filtering with validation triples works as expected using the pipeline."""
        results = pipeline(
            model=self.model,
            dataset=self.dataset,
            training_loop_kwargs={"automatic_memory_optimization": False},
            training_kwargs={"num_epochs": 0, "use_tqdm": False},
            evaluator_kwargs={"filtered": True},
            evaluation_kwargs={"use_tqdm": False},
            device=self.device,
            random_seed=42,
            filter_validation_when_testing=True,
        )
        assert results.metric_results.get_metric("mr") == 1, "The rank should equal 1"


def test_negative_sampler_kwargs():
    """Test whether negative sampler kwargs are correctly passed through."""
    # cf. https://github.com/pykeen/pykeen/issues/1118

    _num_neg_per_pos = 100

    # save a reference to the old init *before* mocking
    old_init = NegativeSampler.__init__
    observed_num_negs_per_pos = []

    def mock_init(*args, **kwargs):
        """Mock init method to record which kwarg arrives."""
        observed_num_negs_per_pos.append(kwargs.get("num_negs_per_pos"))
        old_init(*args, **kwargs)

    # run a small pipeline
    with mock.patch.object(NegativeSampler, "__init__", mock_init):
        pipeline(
            # use sampled training loop ...
            training_loop="slcwa",
            # ... without explicitly selecting a negative sampler ...
            negative_sampler=None,
            # ... but providing custom kwargs
            negative_sampler_kwargs={"num_negs_per_pos": _num_neg_per_pos},
            # other parameters for fast test
            dataset="nations",
            model="distmult",
            epochs=0,
        )
    # the negative sampler must have been created, and always with the custom kwargs
    assert observed_num_negs_per_pos
    assert all(value == _num_neg_per_pos for value in observed_num_negs_per_pos), observed_num_negs_per_pos


def test_resolve_pipeline():
    """Test that resolve_pipeline instantiates all components correctly before training."""
    tf = generate_triples_factory(num_entities=20, num_relations=5, num_triples=100)
    training, testing, validation = tf.split([0.8, 0.1, 0.1])

    resolution = resolve_pipeline(
        training=training,
        testing=testing,
        validation=validation,
        model="TransE",
        model_kwargs={"embedding_dim": 8},
        training_kwargs={"num_epochs": 1, "use_tqdm": False},
        random_seed=42,
    )
    assert isinstance(resolution, ResolutionResult)
    # factories are the exact objects passed in — no copies
    assert resolution.training is training
    assert resolution.testing is testing
    assert resolution.validation is validation
    # all components are fully instantiated before any training
    assert isinstance(resolution.model, Model)
    assert isinstance(resolution.training_loop, TrainingLoop)
    assert isinstance(resolution.evaluator, Evaluator)
    assert isinstance(resolution.stopper, Stopper)
    # training_kwargs have been finalized with defaults applied
    assert resolution.training_kwargs["num_epochs"] == 1
    assert "batch_size" in resolution.training_kwargs
    # configuration snapshot is non-empty
    assert resolution.configuration


def test_training_only():
    """Test training without testing triples (training-only mode, issue #1579)."""
    tf = generate_triples_factory(num_entities=20, num_relations=5, num_triples=100)
    training, testing, validation = tf.split([0.8, 0.1, 0.1])

    result = resolve_pipeline(
        training=training,
        validation=validation,
        model="TransE",
        model_kwargs={"embedding_dim": 8},
        training_kwargs={"num_epochs": 1, "use_tqdm": False},
        random_seed=42,
    ).train()
    assert isinstance(result, TrainResult)
    assert result.testing is None
    assert len(result.losses) == 1

    # evaluate() raises without testing triples ...
    with pytest.raises(ValueError, match="No testing triples"):
        result.evaluate()
    # ... but succeeds when testing is supplied at evaluation time
    pipeline_result = result.evaluate(testing=testing)
    assert isinstance(pipeline_result, PipelineResult)
    assert pipeline_result.metric_results is not None


def test_deferred_evaluate():
    """Test that .evaluate() can use a different testing factory than the one resolved at pipeline setup."""
    tf = generate_triples_factory(num_entities=20, num_relations=5, num_triples=100)
    training, testing_a, testing_b, validation = tf.split([0.7, 0.1, 0.1, 0.1])

    train_result = resolve_pipeline(
        training=training,
        testing=testing_a,
        validation=validation,
        model="TransE",
        model_kwargs={"embedding_dim": 8},
        training_kwargs={"num_epochs": 1, "use_tqdm": False},
        random_seed=42,
    ).train()

    # default: evaluates on testing_a
    result_a = train_result.evaluate()
    # override: evaluates on testing_b
    result_b = train_result.evaluate(testing=testing_b)

    assert isinstance(result_a, PipelineResult)
    assert isinstance(result_b, PipelineResult)
    # results should differ because the evaluation sets differ
    assert result_a.metric_results.to_dict() != result_b.metric_results.to_dict()


def test_inductive_pipeline_evaluation_uses_local_entity_ids():
    """Test that filtered inductive evaluation does not mix transductive entity IDs."""
    dataset = create_inductive_dataset(
        num_relations=3,
        num_entities_transductive=13,
        num_triples_training=33,
        num_entities_inductive=5,
        num_triples_inference=20,
        num_triples_testing=20,
    )

    result = pipeline(
        training=dataset.transductive_training,
        testing=dataset.inductive_testing,
        model="InductiveNodePiece",
        model_kwargs={
            "inference_factory": dataset.inductive_inference,
            "embedding_dim": 4,
            "num_tokens": 2,
        },
        training_kwargs={"num_epochs": 0, "use_tqdm": False},
        training_loop_kwargs={"mode": "training"},
        evaluator_kwargs={"mode": "validation"},
        evaluation_kwargs={"use_tqdm": False},
        device="cpu",
        random_seed=42,
    )

    assert result.metric_results is not None


def _resolve_loss(**kwargs) -> Loss:
    """Resolve a pipeline on Nations and return the loss instance the model was built with."""
    kwargs.setdefault("model_kwargs", {}).setdefault("embedding_dim", 8)
    return resolve_pipeline(dataset="nations", random_seed=0, **kwargs).model.loss


def test_pipeline_uses_model_loss_default():
    """Test that a model without an explicitly requested loss is built with its own ``loss_default``."""
    # ConvE declares BCEAfterSigmoidLoss; before, the loss resolver's default silently won instead
    assert isinstance(_resolve_loss(model="ConvE"), BCEAfterSigmoidLoss)


def test_pipeline_uses_model_loss_default_kwargs():
    """Test that ``loss_default_kwargs`` are used along with ``loss_default``."""
    loss = _resolve_loss(model="PairRE")
    assert isinstance(loss, NSSALoss)
    # PairRE.loss_default_kwargs, not NSSALoss's own default margin
    assert loss.margin == pytest.approx(12.0)


def test_pipeline_loss_default_is_noop_for_margin_ranking_models():
    """Test that models inheriting the base ``loss_default`` are unaffected."""
    # TransE names no loss of its own, so it inherits Model.loss_default -- exactly what the loss
    # resolver produced before, i.e., previously reported results for such models do not change
    loss = _resolve_loss(model="TransE")
    assert isinstance(loss, MarginRankingLoss)
    assert loss.margin == pytest.approx(1.0)


def test_pipeline_explicit_loss_wins():
    """Test that an explicitly requested loss is not overridden by the model's default."""
    assert isinstance(_resolve_loss(model="ConvE", loss="MarginRanking"), MarginRankingLoss)
    # ... also when it is passed inside model_kwargs
    assert isinstance(_resolve_loss(model="ConvE", model_kwargs={"loss": "MarginRanking"}), MarginRankingLoss)


def test_pipeline_loss_kwargs_without_loss():
    """Test that ``loss_kwargs`` given without a ``loss`` are applied to the model's default loss."""
    loss = _resolve_loss(model="PairRE", loss_kwargs={"margin": 2.0})
    assert isinstance(loss, NSSALoss)
    assert loss.margin == pytest.approx(2.0)
    # the remaining defaults of the model are kept
    assert loss.inverse_softmax_temperature == pytest.approx(1.0)


@pytest.mark.parametrize("tf_cls", [CoreTriplesFactory, TriplesFactory])
def test_loading_training_triples_factory(tf_cls: type[CoreTriplesFactory]):
    """Test re-loading the training triples factory."""
    result = pipeline(model="rescal", dataset="nations", training_kwargs={"num_epochs": 0})
    with tempfile.TemporaryDirectory() as directory:
        result.save_to_directory(directory)
        tf_cls.from_path_binary(pathlib.Path(directory, "training_triples"))


def test_pipeline_forbidden_model_kwargs() -> None:
    """Test that passing a parameter which the model fills in itself explains how to customize it instead."""
    with pytest.raises(TypeError, match=r"sets 'entity_representations_kwargs' itself.*ERModel directly"):
        pipeline(dataset="Nations", model="TransE", model_kwargs={"entity_representations_kwargs": {}})
