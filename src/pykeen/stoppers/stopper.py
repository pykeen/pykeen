"""Basic stoppers."""

import logging
import pathlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import torch

__all__ = [
    "NopStopper",
    "Stopper",
]

logger = logging.getLogger(__name__)


class Stopper(ABC):
    """A harness for stopping training."""

    @property
    def best_epoch(self) -> int | None:
        """Return the epoch at which the best result occurred, if any."""
        return None

    @abstractmethod
    def should_evaluate(self, epoch: int) -> bool:
        """Check if the stopper should be evaluated on the given epoch."""

    @abstractmethod
    def should_stop(self, epoch: int) -> bool:
        """Validate on validation set and check for termination condition."""

    @abstractmethod
    def get_summary_dict(self) -> Mapping[str, Any]:
        """Get a summary dict."""

    def _write_from_summary_dict(  # noqa: B027
        self,
        *,
        frequency: int,
        patience: int,
        remaining_patience: int,
        relative_delta: float,
        metric: str,
        larger_is_better: bool,
        results: list[float],
        stopped: bool,
        best_epoch: int,
        best_metric: float,
    ) -> None:
        pass

    def _restore_best_model_state_dict(self, state_dict: Mapping[str, Any]) -> None:  # noqa: B027
        """Restore the model weights of the best epoch, e.g., when resuming training from a checkpoint.

        :param state_dict: the model's state dict at the best epoch
        """

    @staticmethod
    def load_summary_dict_from_training_loop_checkpoint(path: str | pathlib.Path) -> Mapping[str, Any]:
        """Load the summary dict from a training loop checkpoint.

        :param path: Path of the file where to store the state in.

        :returns: The summary dict of the stopper at the time of saving the checkpoint.
        """
        logger.info(f"=> loading stopper summary dict from training loop checkpoint in '{path}'")
        checkpoint = torch.load(path, weights_only=False)
        logger.info(f"=> loaded stopper summary dictionary from checkpoint in '{path}'")
        return checkpoint["stopper_dict"]


class NopStopper(Stopper):
    """A stopper that does nothing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Instantiate a no-op stopper and throw away all arguments."""

    def should_evaluate(self, epoch: int) -> bool:
        """Return false; should never evaluate."""
        return False

    def should_stop(self, epoch: int) -> bool:
        """Return false; should never stop."""
        return False

    def get_summary_dict(self) -> Mapping[str, Any]:
        """Return empty mapping, doesn't have any attributes."""
        return {}
