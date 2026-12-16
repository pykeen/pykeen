"""Test hyperparameter optimization."""

import inspect
import tempfile
import unittest
from collections.abc import Collection, Mapping
from typing import Any
from unittest.mock import MagicMock, patch

import optuna
import pytest
from class_resolver import get_subclasses
from optuna.study.study import ObjectiveFuncType
from optuna.trial import TrialState
from torch.optim import Adam

from pykeen.datasets.nations import (
    NATIONS_TEST_PATH,
    NATIONS_TRAIN_PATH,
    NATIONS_VALIDATE_PATH,
    Nations,
    NationsLiteral,
)
from pykeen.evaluation import RankBasedEvaluator
from pykeen.hpo import hpo_pipeline
from pykeen.hpo.hpo import ExtraKeysError, HpoPipelineResult, Objective, suggest_kwargs
from pykeen.losses import Loss, MarginRankingLoss
from pykeen.models import (
    ERModel,
    FixedModel,
    InductiveERModel,
    LiteralModel,
    MarginalDistributionBaseline,
    Model,
    SoftInverseTripleBaseline,
)
from pykeen.regularizers import Regularizer
from pykeen.sampling import NegativeSampler
from pykeen.stoppers.stopper import NopStopper
from pykeen.trackers import ResultTracker, tracker_resolver
from pykeen.trackers.base import PythonResultTracker
from pykeen.training import LCWATrainingLoop, TrainingLoop
from pykeen.triples import TriplesFactory


class TestInvalidConfigurations(unittest.TestCase):
    """Tests of invalid HPO configurations."""

    def test_earl_stopping_with_optimize_epochs(self) -> None:
        """Assert that the pipeline raises a value error."""
        with pytest.raises(ValueError, match="can not use early stopping while optimizing epochs"):
            hpo_pipeline(
                dataset="kinships",
                model="transe",
                stopper="early",
                training_kwargs_ranges={"epochs": ...},
            )


class TestHPOObjective(unittest.TestCase):
    """Test HPO objective."""

    def _test_re_raise(self, exception_cls: type[Exception]) -> None:
        """Test that an exception raised by the pipeline is re-raised, after ending the tracker's run."""
        objective = Objective(
            dataset=Nations,
            model=FixedModel,
            loss=MarginRankingLoss,
            optimizer=Adam,
            training_loop=LCWATrainingLoop,
            stopper=NopStopper,
            evaluator=RankBasedEvaluator,
            result_tracker=PythonResultTracker,
            metric="...",
        )
        error = exception_cls("pipeline failed")
        with (
            patch("pykeen.hpo.hpo.pipeline", side_effect=error) as mock_pipeline,
            patch.object(PythonResultTracker, "end_run") as mock_end_run,
            pytest.raises(exception_cls) as exc_info,
        ):
            objective(trial=MagicMock())
        assert exc_info.value is error
        mock_pipeline.assert_called_once()
        mock_end_run.assert_called_once_with(success=False)

    def test_re_raise_memory_error(self) -> None:
        """Check that memory errors are re-raised (to be caught by study.optimize)."""
        self._test_re_raise(exception_cls=MemoryError)

    def test_re_raise_runtime_error(self) -> None:
        """Check that runtime errors are re-raised (to be caught by study.optimize)."""
        self._test_re_raise(exception_cls=RuntimeError)


@pytest.mark.slow
class TestHyperparameterOptimization(unittest.TestCase):
    """Test hyperparameter optimization."""

    def test_run(self) -> None:
        """Test simply making a study."""
        hpo_pipeline_result = hpo_pipeline(
            dataset="nations",
            model="TransE",
            training_kwargs={"num_epochs": 5, "use_tqdm": False},
            n_trials=2,
        )
        df = hpo_pipeline_result.study.trials_dataframe(multi_index=True)
        # Check a model param is optimized
        assert ("params", "model.embedding_dim") in df.columns
        # Check a loss param is optimized
        assert ("params", "loss.margin") in df.columns
        assert ("params", "training.num_epochs") not in df.columns

    def test_fail_invalid_kwarg_ranges(self) -> None:
        """Test that an exception is thrown if an incorrect argument is passed."""
        with pytest.raises(ExtraKeysError, match="garbage_key"):
            hpo_pipeline(
                dataset="Nations",
                model="TransE",
                n_trials=1,
                training_loop="sLCWA",
                training_kwargs={"num_epochs": 5, "use_tqdm": False},
                negative_sampler_kwargs_ranges={
                    "garbage_key": {"type": int, "low": 1, "high": 100},
                },
            )

    def test_specified_model_hyperparameter(self) -> None:
        """Test making a study that has a specified model hyperparameter."""
        target_embedding_dim = 50
        hpo_pipeline_result = hpo_pipeline(
            dataset="nations",
            model="TransE",
            model_kwargs={"embedding_dim": target_embedding_dim},
            training_kwargs={"num_epochs": 5, "use_tqdm": False},
            n_trials=2,
        )
        df = hpo_pipeline_result.study.trials_dataframe(multi_index=True)
        # Check a model param is NOT optimized
        assert ("params", "model.embedding_dim") not in df.columns
        # Check a loss param is optimized
        assert ("params", "loss.margin") in df.columns

    def test_specified_loss_hyperparameter(self) -> None:
        """Test making a study that has a specified loss hyperparameter."""
        hpo_pipeline_result = hpo_pipeline(
            dataset="nations",
            model="TransE",
            loss_kwargs={"margin": 1.0},
            training_kwargs={"num_epochs": 5, "use_tqdm": False},
            n_trials=2,
        )
        df = hpo_pipeline_result.study.trials_dataframe(multi_index=True)
        # Check a model param is optimized
        assert ("params", "model.embedding_dim") in df.columns
        # Check a loss param is NOT optimized
        assert ("params", "loss.margin") not in df.columns

    def test_specified_loss_and_model_hyperparameter(self) -> None:
        """Test making a study that has a specified loss hyperparameter."""
        target_embedding_dim = 50
        hpo_pipeline_result = hpo_pipeline(
            dataset="nations",
            model="TransE",
            model_kwargs={"embedding_dim": target_embedding_dim},
            loss="MarginRankingLoss",
            loss_kwargs={"margin": 1.0},
            training_kwargs={"num_epochs": 5, "use_tqdm": False},
            n_trials=2,
        )
        df = hpo_pipeline_result.study.trials_dataframe(multi_index=True)
        # Check a model param is NOT optimized
        assert ("params", "model.embedding_dim") not in df.columns
        # Check a loss param is NOT optimized
        assert ("params", "loss.margin") not in df.columns

    def test_specified_range(self) -> None:
        """Test making a study that has a specified hyperparameter."""
        hpo_pipeline_result = hpo_pipeline(
            dataset="nations",
            model="TransE",
            model_kwargs_ranges={
                "embedding_dim": {"type": int, "low": 60, "high": 80, "q": 10},
            },
            loss_kwargs_ranges={
                "margin": {"type": int, "low": 1, "high": 2},
            },
            training_kwargs={"num_epochs": 5, "use_tqdm": False},
            n_trials=2,
        )
        df = hpo_pipeline_result.study.trials_dataframe(multi_index=True)
        assert ("params", "model.embedding_dim") in df.columns
        assert df["params", "model.embedding_dim"].isin({60.0, 70.0, 80.0}).all()

        assert ("params", "loss.margin") in df.columns
        assert df["params", "loss.margin"].isin({1, 2}).all()

    def test_sampling_values_from_2_power_x(self) -> None:
        """Test making a study that has a range defined by f(x) = 2^x."""
        model_kwargs_ranges = {
            "embedding_dim": {"type": int, "low": 0, "high": 4, "scale": "power_two"},
        }
        objective = _test_suggest(model_kwargs_ranges)
        study = optuna.create_study()
        study.optimize(objective, n_trials=2)

        df = study.trials_dataframe(multi_index=True)
        assert ("params", "model.embedding_dim") in df.columns
        assert df["params", "model.embedding_dim"].isin({1, 2, 4, 8, 16}).all()

    def test_sampling_values_from_power_x(self) -> None:
        """Test making a study that has a range defined by f(x) = base^x."""
        kwargs_ranges = {
            "embedding_dim": {"type": int, "low": 0, "high": 2, "scale": "power", "base": 10},
        }
        objective = _test_suggest(kwargs_ranges)
        study = optuna.create_study()
        study.optimize(objective, n_trials=2)

        df = study.trials_dataframe(multi_index=True)
        assert ("params", "model.embedding_dim") in df.columns
        values = df[("params", "model.embedding_dim")]
        assert values.isin({1, 10, 100}).all(), f"Got values: {values}"

    def test_failing_trials(self) -> None:
        """Test whether failing trials are correctly reported."""

        class MockResultTracker(MagicMock, ResultTracker):
            """A mock result tracker."""

            # replace the method with a mock to observe the calls
            end_run = MagicMock()

        tracker_resolver.register(MockResultTracker)

        mock_result_tracker = MockResultTracker()
        result = hpo_pipeline(
            dataset="nations",
            model="distmult",
            model_kwargs_ranges={
                "embedding_dim": {
                    "type": int,
                    "low": -10,
                    "high": -1,  # will fail
                },
            },
            n_trials=1,
            result_tracker=mock_result_tracker,
        )
        # verify failure
        assert all(t.state == TrialState.FAIL for t in result.study.trials)
        assert all(ca[1]["success"] is False for ca in mock_result_tracker.end_run.call_args_list)


def _test_suggest(kwargs_ranges: Mapping[str, Any]) -> ObjectiveFuncType:
    def objective(trial: optuna.trial.Trial) -> float:
        suggest_kwargs(prefix="model", trial=trial, kwargs_ranges=kwargs_ranges)
        return 1.0

    return objective


@pytest.mark.slow
class TestHPODatasets(unittest.TestCase):
    """Test different ways of loading data in HPO."""

    def test_custom_dataset_instance(self) -> None:
        """Test passing a pre-instantiated dataset to HPO."""
        hpo_pipeline_result = self._help_test_hpo(
            study_name="HPO with custom dataset instance",
            dataset=Nations(),  # mock a "custom" dataset by using one already available
        )
        # Since custom data was passed, we can't store any of this
        assert "dataset" not in hpo_pipeline_result.study.user_attrs
        assert "training" not in hpo_pipeline_result.study.user_attrs
        assert "testing" not in hpo_pipeline_result.study.user_attrs
        assert "validation" not in hpo_pipeline_result.study.user_attrs

    def test_custom_dataset_cls(self) -> None:
        """Test passing a dataset class to HPO."""
        hpo_pipeline_result = self._help_test_hpo(
            study_name="HPO with custom dataset class",
            dataset=Nations,
        )
        # currently, any custom data doesn't get stored.
        assert "dataset" not in hpo_pipeline_result.study.user_attrs
        # self.assertEqual(Nations.get_normalized_name(), hpo_pipeline_result.study.user_attrs['dataset'])
        assert "training" not in hpo_pipeline_result.study.user_attrs
        assert "testing" not in hpo_pipeline_result.study.user_attrs
        assert "validation" not in hpo_pipeline_result.study.user_attrs

    def test_custom_dataset_path(self) -> None:
        """Test passing a dataset class to HPO."""
        hpo_pipeline_result = self._help_test_hpo(
            study_name="HPO with custom dataset path",
            dataset=NATIONS_TRAIN_PATH,
        )
        assert "dataset" in hpo_pipeline_result.study.user_attrs
        assert str(NATIONS_TRAIN_PATH) == hpo_pipeline_result.study.user_attrs["dataset"]
        assert "training" not in hpo_pipeline_result.study.user_attrs
        assert "testing" not in hpo_pipeline_result.study.user_attrs
        assert "validation" not in hpo_pipeline_result.study.user_attrs

    def test_custom_tf_object(self) -> None:
        """Test using a custom triples factories with HPO.

        .. seealso::

            https://github.com/pykeen/pykeen/issues/230
        """
        tf = TriplesFactory.from_path(path=NATIONS_TRAIN_PATH)
        training, testing, validation = tf.split([0.8, 0.1, 0.1], random_state=0)

        hpo_pipeline_result = self._help_test_hpo(
            study_name="HPO with custom triples factories",
            training=training,
            testing=testing,
            validation=validation,
        )
        assert "dataset" not in hpo_pipeline_result.study.user_attrs
        # Since there's no source path information, these shouldn't be
        # added, even if it might be possible to infer path information
        # from the triples factories
        assert "training" not in hpo_pipeline_result.study.user_attrs
        assert "testing" not in hpo_pipeline_result.study.user_attrs
        assert "validation" not in hpo_pipeline_result.study.user_attrs

    def test_custom_paths(self) -> None:
        """Test using a custom triples paths with HPO."""
        hpo_pipeline_result = self._help_test_hpo(
            study_name="HPO with custom triples paths",
            training=NATIONS_TRAIN_PATH,  # mock "custom" paths
            testing=NATIONS_TEST_PATH,
            validation=NATIONS_VALIDATE_PATH,
        )
        assert "dataset" not in hpo_pipeline_result.study.user_attrs
        # Since paths were passed for training, testing, and validation,
        # they should be stored as study-level attributes
        assert "training" in hpo_pipeline_result.study.user_attrs
        assert str(NATIONS_TRAIN_PATH) == hpo_pipeline_result.study.user_attrs["training"]
        assert "testing" in hpo_pipeline_result.study.user_attrs
        assert str(NATIONS_TEST_PATH) == hpo_pipeline_result.study.user_attrs["testing"]
        assert "validation" in hpo_pipeline_result.study.user_attrs
        assert str(NATIONS_VALIDATE_PATH) == hpo_pipeline_result.study.user_attrs["validation"]

    def _help_test_hpo(self, **kwargs: Any) -> HpoPipelineResult:
        hpo_pipeline_result = hpo_pipeline(
            **kwargs,
            model="TransE",
            n_trials=1,
            training_kwargs={"num_epochs": 1, "use_tqdm": False},
            evaluation_kwargs={"use_tqdm": False},
        )
        with tempfile.TemporaryDirectory() as directory:
            hpo_pipeline_result.save_to_directory(directory)
        return hpo_pipeline_result


@pytest.mark.slow
class TestHyperparameterOptimizationLiterals(unittest.TestCase):
    """Test hyperparameter optimization."""

    def test_run(self) -> None:
        """Test simply making a study."""
        hpo_pipeline_result = hpo_pipeline(
            dataset=NationsLiteral,
            model="DistMultLiteral",
            training_kwargs={"num_epochs": 5, "use_tqdm": False},
            n_trials=2,
        )
        df = hpo_pipeline_result.study.trials_dataframe(multi_index=True)
        # Check a model param is optimized
        assert ("params", "model.embedding_dim") in df.columns
        # Check a loss param is optimized
        assert ("params", "loss.margin") in df.columns
        assert ("params", "training.num_epochs") not in df.columns


@pytest.mark.parametrize(
    ("base_cls", "ignore"),
    [
        (Loss, []),
        (Regularizer, []),
        (Model, [InductiveERModel, LiteralModel, ERModel, SoftInverseTripleBaseline, MarginalDistributionBaseline]),
        (NegativeSampler, []),
        (TrainingLoop, []),
    ],
)
def test_hpo_defaults(base_cls: type, ignore: Collection[type]) -> None:
    """Test HPO defaults for components that are used in the HPO pipeline."""
    classes = set(get_subclasses(base_cls))

    assert classes.issuperset(ignore)
    classes.difference_update(ignore)

    # ignore abstract classes
    abstract_classes = {cls for cls in classes if inspect.isabstract(cls)}
    classes.difference_update(abstract_classes)

    # verify that all classes have the hpo_default dictionary
    assert all(isinstance(getattr(cls, "hpo_default", None), dict) for cls in classes)

    # verify that we can bind the keys to the __init__'s signature
    # note: this is only of limited use since many have **kwargs which
    for cls in classes:
        signature = inspect.signature(cls.__init__)
        assert hasattr(cls, "hpo_default")
        signature.bind_partial(dict.fromkeys(cls.hpo_default))
