"""Tracking results in local files."""

import csv
import datetime as dt
import json
import logging
import pathlib
from collections.abc import Mapping
from typing import IO, Any, ClassVar

from .base import ResultTracker
from ..constants import PYKEEN_LOGS
from ..utils import flatten_dictionary, normalize_path

__all__ = [
    "CSVResultTracker",
    "FileResultTracker",
    "JSONResultTracker",
]

logger = logging.getLogger(__name__)


def _format_key(key: str, prefix: str | None = None) -> str:
    """Prepend prefix is necessary."""
    if prefix is None:
        return key
    return f"{prefix}.{key}"


class FileResultTracker(ResultTracker):
    """Tracking results to a file.

    Also allows monitoring experiments, e.g. by

    .. code-block::

        tail -f results.txt | grep "hits_at_10"
    """

    #: The file extension for this writer (do not include dot)
    extension: ClassVar[str]

    #: The file where the results are written to.
    file: IO[str]

    def __init__(
        self,
        path: str | pathlib.Path | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize the tracker.

        :param path: The path of the log file.
        :param name: The default file name for a file if no path is given. If no default
            is given, the current time is used.
        """
        if name is None:
            name = dt.datetime.now().isoformat()  # noqa: DTZ005 -- local time is intended for file names
        path = normalize_path(path, default=PYKEEN_LOGS.joinpath(f"{name}.{self.extension}"), mkdir=True, is_file=True)
        logger.info(f"Logging to {path.as_uri()}.")
        self.file = path.open(mode="w", newline="", encoding="utf8")

    def end_run(self, success: bool = True) -> None:  # noqa: D102
        self.file.close()


class CSVResultTracker(FileResultTracker):
    """Tracking results to a CSV file.

    Also allows monitoring experiments, e.g. by

    .. code-block::

        tail -f results.txt | grep "hits_at_10"
    """

    extension = "csv"

    #: The column names
    HEADER = "type", "step", "key", "value"

    def __init__(
        self,
        path: str | pathlib.Path | None = None,
        name: str | None = None,
        **kwargs,
    ) -> None:
        """Initialize the tracker.

        :param path: The path of the log file.
        :param name: The default file name for a file if no path is given. If no default
            is given, the current time is used.
        :param kwargs: Additional keyword based arguments forwarded to csv.writer.
        """
        super().__init__(path=path, name=name)
        self.csv_writer = csv.writer(self.file, **kwargs)

    def start_run(self, run_name: str | None = None) -> None:  # noqa: D102
        self.csv_writer.writerow(self.HEADER)

    def _write(
        self,
        dictionary: Mapping[str, Any],
        label: str,
        step: int | None,
        prefix: str | None,
    ) -> None:
        dictionary = flatten_dictionary(dictionary=dictionary, prefix=prefix)
        self.csv_writer.writerows((label, step, key, value) for key, value in dictionary.items())
        self.file.flush()

    def log_params(  # noqa: D102
        self,
        params: Mapping[str, Any],
        prefix: str | None = None,
    ) -> None:
        self._write(dictionary=params, label="parameter", step=0, prefix=prefix)

    def log_metrics(  # noqa: D102
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
        prefix: str | None = None,
    ) -> None:
        self._write(dictionary=metrics, label="metric", step=step, prefix=prefix)


class JSONResultTracker(FileResultTracker):
    """Tracking results to a JSON lines file.

    Also allows monitoring experiments, e.g. by

    .. code-block::

        tail -f results.txt | grep "hits_at_10"
    """

    extension = "jsonl"

    def _write(self, obj) -> None:
        # values which are not JSON serializable, e.g., loss instances or initializer functions in the model kwargs,
        # are written as strings, as done by the CSV tracker
        print(json.dumps(obj, default=str), file=self.file, flush=True)

    def log_params(  # noqa: D102
        self,
        params: Mapping[str, Any],
        prefix: str | None = None,
    ) -> None:
        self._write({"params": params, "prefix": prefix})

    def log_metrics(  # noqa: D102
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
        prefix: str | None = None,
    ) -> None:
        self._write({"metrics": metrics, "prefix": prefix, "step": step})
