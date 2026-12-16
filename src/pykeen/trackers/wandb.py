"""An adapter for Weights and Biases."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .base import ResultTracker
from ..utils import flatten_dictionary

if TYPE_CHECKING:
    import wandb.wandb_run

__all__ = [
    "WANDBResultTracker",
]


class WANDBResultTracker(ResultTracker):
    """A tracker for Weights and Biases.

    Note that you have to perform wandb login beforehand.
    """

    #: The WANDB run
    run: wandb.wandb_run.Run | None

    def __init__(
        self,
        project: str,
        offline: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize result tracking via WANDB.

        :param project: project name your WANDB login has access to.
        :param offline: whether to run in offline mode, i.e, without syncing with the
            wandb server.
        :param kwargs: additional keyword arguments passed to :func:`wandb.init`. If
            ``allow_val_change`` is given, it is also used when logging parameters,
            e.g., to allow updating the configuration of a resumed run.

        :raises ValueError: If the project name is given as None
        """
        import wandb as _wandb

        self.wandb = _wandb
        if project is None:
            raise ValueError("Weights & Biases requires a project name.")
        self.project = project

        if offline:
            os.environ[self.wandb.env.MODE] = "dryrun"
        self.kwargs = kwargs
        self.run = None

    def start_run(self, run_name: str | None = None) -> None:  # noqa: D102
        self.run = self.wandb.init(project=self.project, name=run_name, **self.kwargs)

    def end_run(self, success: bool = True) -> None:  # noqa: D102
        if self.run is None:
            raise ValueError("run was not started")
        self.run.finish(exit_code=0 if success else -1)
        self.run = None

    def log_metrics(  # noqa: D102
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
        prefix: str | None = None,
    ) -> None:
        if self.run is None:
            raise AssertionError("start_run must be called before logging any metrics")
        metrics = flatten_dictionary(dictionary=metrics, prefix=prefix)
        self.run.log(metrics, step=step)

    def log_params(self, params: Mapping[str, Any], prefix: str | None = None) -> None:  # noqa: D102
        if self.run is None:
            raise AssertionError("start_run must be called before logging any metrics")
        params = flatten_dictionary(dictionary=params, prefix=prefix)
        self.run.config.update(params, allow_val_change=self.kwargs.get("allow_val_change"))
