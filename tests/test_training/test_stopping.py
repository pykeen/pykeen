"""Test that training loops work correctly."""

import pathlib
import tempfile
import unittest
from typing import ClassVar

import torch
from torch import optim

from pykeen.datasets import Nations
from pykeen.models import FixedModel, Model, TransE
from pykeen.stoppers.early_stopping import EarlyStopper
from pykeen.training import SLCWATrainingLoop
from pykeen.triples import GroupedSLCWABatch, SLCWABatch, TriplesFactory
from pykeen.typing import RANK_REALISTIC, SIDE_BOTH, FloatTensor
from tests.mocks import MockEvaluator


class DummyTrainingLoop(SLCWATrainingLoop):
    """A wrapper around SLCWATrainingLoop."""

    def __init__(  # noqa:D107
        self,
        model: Model,
        triples_factory: TriplesFactory,
        sub_batch_size: int,
        automatic_memory_optimization: bool = False,
    ) -> None:
        super().__init__(
            model=model,
            triples_factory=triples_factory,
            optimizer=optim.Adam(lr=1.0, params=model.parameters()),
            automatic_memory_optimization=automatic_memory_optimization,
        )
        self.sub_batch_size = sub_batch_size

    def _process_batch(
        self,
        batch: SLCWABatch | GroupedSLCWABatch,
        start: int,
        stop: int,
        label_smoothing: float = 0.0,
        slice_size: int | None = None,
    ) -> FloatTensor:
        assert (stop - start) <= self.sub_batch_size
        return super()._process_batch(
            batch=batch,
            start=start,
            stop=stop,
            label_smoothing=label_smoothing,
            slice_size=slice_size,
        )


class TestTrainingEarlyStopping(unittest.TestCase):
    """Tests for early stopping during training."""

    batch_size: int = 128
    #: The window size used by the early stopper
    patience: int = 2
    #: The mock losses the mock evaluator will return
    mock_losses: ClassVar[list[float]] = [10.0, 9.0, 8.0, 8.0, 8.0, 8.0]
    #: The (zeroed) index  - 1 at which stopping will occur
    stop_constant: int = 4
    #: The minimum improvement
    delta: float = 0.0
    #: The best results
    best_results: ClassVar[list[float]] = [10.0, 9.0, 8.0, 8.0, 8.0]

    def setUp(self) -> None:
        """Prepare for testing the early stopper."""
        # Set automatic_memory_optimization to false for tests
        self.mock_evaluator = MockEvaluator(key=("hits_at_10", SIDE_BOTH, RANK_REALISTIC), values=self.mock_losses)
        self.triples_factory = Nations()
        assert self.triples_factory.validation is not None
        self.model = FixedModel(triples_factory=self.triples_factory.training)
        self.stopper = EarlyStopper(
            model=self.model,
            evaluator=self.mock_evaluator,
            training_triples_factory=self.triples_factory.training,
            evaluation_triples_factory=self.triples_factory.validation,
            patience=self.patience,
            relative_delta=self.delta,
            larger_is_better=False,
            frequency=1,
        )

    def test_early_stopper_best_epoch_model_retrieval(self) -> None:
        """Test if the best epoch model is returned when using the early stopper."""
        training_loop = DummyTrainingLoop(
            model=self.model,
            triples_factory=self.triples_factory.training,
            sub_batch_size=self.batch_size,
        )

        _ = training_loop.train(
            triples_factory=self.triples_factory.training,
            num_epochs=10,
            batch_size=self.batch_size,
            stopper=self.stopper,
            use_tqdm=False,
        )
        assert training_loop._epoch == self.stop_constant + 1

    def test_early_stopper_resume_from_checkpoint(self):
        """Test that resuming from a checkpoint with an early stopper restores the best epoch's weights."""
        training = self.triples_factory.training
        validation = self.triples_factory.validation
        assert validation is not None
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_directory = pathlib.Path(directory)

            def _train(values: list[float], random_seed: int, num_epochs: int) -> tuple[Model, EarlyStopper]:
                # note: each run creates a new stopper, as happens when the training script is re-run
                model = TransE(triples_factory=training, embedding_dim=8, random_seed=random_seed)
                stopper = EarlyStopper(
                    model=model,
                    evaluator=MockEvaluator(key=("hits_at_10", SIDE_BOTH, RANK_REALISTIC), values=values),
                    training_triples_factory=training,
                    evaluation_triples_factory=validation,
                    patience=3,
                    relative_delta=0.0,
                    larger_is_better=False,
                    frequency=1,
                    best_model_path=checkpoint_directory.joinpath(f"best-{random_seed}.pt"),
                )
                SLCWATrainingLoop(model=model, triples_factory=training).train(
                    triples_factory=training,
                    num_epochs=num_epochs,
                    batch_size=self.batch_size,
                    stopper=stopper,
                    checkpoint_directory=checkpoint_directory,
                    checkpoint_name="checkpoint.pt",
                    checkpoint_frequency=0,
                    use_tqdm=False,
                )
                return model, stopper

            # first run: the best result occurs at epoch 1, and training is interrupted after epoch 3
            _, stopper = _train(values=[1.0, 2.0, 3.0], random_seed=0, num_epochs=3)
            assert not stopper.stopped
            assert stopper.best_epoch == 1

            # the checkpoint has to contain the weights of the best epoch
            checkpoint = torch.load(checkpoint_directory.joinpath("checkpoint.pt"), weights_only=False)
            best_epoch_checkpoint = checkpoint["best_epoch_model_checkpoint"]
            assert best_epoch_checkpoint is not None
            assert best_epoch_checkpoint["epoch"] == 1

            # second run: resume from the checkpoint; the next result exhausts the patience at epoch 4
            model, stopper = _train(values=[4.0], random_seed=1, num_epochs=6)
            assert stopper.stopped
            assert stopper.best_epoch == 1
            # the model has to be reset to the weights of the best epoch
            for key, value in best_epoch_checkpoint["model_state_dict"].items():
                assert torch.equal(model.state_dict()[key], value), key
