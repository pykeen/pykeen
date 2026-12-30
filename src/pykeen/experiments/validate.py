"""A validator for experimental settings."""

from __future__ import annotations

import inspect
import pathlib
from collections.abc import Callable, Iterable
from typing import Optional, TypeVar, Union

from class_resolver import Hint
from torch import nn

from .cli import HERE
from ..datasets import dataset_resolver
from ..evaluation.evaluator import normalize_flattened_metric_results
from ..evaluation.rank_based_evaluator import RankBasedEvaluator
from ..losses import loss_resolver
from ..models import Model, model_resolver
from ..optimizers import optimizer_resolver
from ..regularizers import regularizer_resolver
from ..sampling import negative_sampler_resolver
from ..training import training_loop_resolver
from ..typing import FloatTensor
from ..utils import CONFIGURATION_FILE_FORMATS, load_configuration, normalize_string

X = TypeVar("X")
_SKIP_NAMES = {
    "loss",
    "entity_embeddings",
    "init",
    "random_seed",
    "regularizer",
    "relation_embeddings",
    "return",
    "triples_factory",
    "device",
}
_SKIP_ANNOTATIONS = {
    nn.Embedding,
    Optional[nn.Embedding],  # noqa:UP045
    type[nn.Embedding],
    Optional[type[nn.Embedding]],  # noqa:UP045
    nn.Module,
    Optional[nn.Module],  # noqa:UP045
    type[nn.Module],
    Optional[type[nn.Module]],  # noqa:UP045
    Model,
    Optional[Model],  # noqa:UP045
    type[Model],
    Optional[type[Model]],  # noqa:UP045
    Union[str, Callable[[FloatTensor], FloatTensor]],  # noqa:UP007
    Hint[nn.Module],
}
_SKIP_EXTRANEOUS = {
    "predict_with_sigmoid",
    "use_inverse_triples",
}


def iterate_config_paths() -> Iterable[tuple[str, pathlib.Path, pathlib.Path]]:
    """Iterate over all configuration paths."""
    for model_directory in HERE.iterdir():
        if model_directory.name not in model_resolver.lookup_dict:
            continue
        for config in model_directory.iterdir():
            path = model_directory.joinpath(config)
            if not path.is_file() or path.suffix not in CONFIGURATION_FILE_FORMATS:
                continue
            yield model_directory.name, config, path


def get_configuration_errors(path: str | pathlib.Path) -> list[str]:  # noqa: C901
    """Get a list of errors with a given experimental configuration JSON file."""
    configuration = load_configuration(path)

    pipeline = configuration.get("pipeline")
    if pipeline is None:
        raise ValueError("No pipeline")

    errors = []

    def _check(  # noqa:C901
        test_dict: dict[str, str],
        key: str,
        choices: dict[str, type[X]],
        *,
        required: bool = True,
        normalize: bool = False,
        suffix: str | None = None,
        check_kwargs: bool = False,
        required_kwargs: set[str] | None = None,
        allowed_missing_kwargs: set[str] | None = None,
    ) -> str | None:
        value = test_dict.get(key)
        if value is None:
            if not required:
                return None
            errors.append(f"No key: {key}")
            return None
        if normalize:
            if not isinstance(value, str):
                raise TypeError
            value = normalize_string(value, suffix=suffix)
        if value not in choices:
            errors.append(f"Invalid {key}: {value}. Should be one of {sorted(choices)}")
            return None

        if not check_kwargs:
            return None

        kwargs_key = f"{key}_kwargs"
        kwargs_value = test_dict.get(kwargs_key)
        if kwargs_value is None:
            errors.append(f'Missing "{kwargs_key}" entry for {value}')
            return None

        choice = choices[value]
        signature = inspect.signature(choice.__init__)

        extraneous_kwargs = []
        for name in kwargs_value:
            if name == "self":
                continue
            if name not in signature.parameters and name not in _SKIP_EXTRANEOUS:
                extraneous_kwargs.append(name)
        if extraneous_kwargs:
            _x = "\n".join(f"    {name}" for name in extraneous_kwargs)
            errors.append(
                f"""Extraneous keys in {kwargs_key} for {choice}:\n{_x}""",
            )

        if allowed_missing_kwargs and required_kwargs:
            raise ValueError("can not specify both allowed and required")

        if allowed_missing_kwargs is None:
            allowed_missing_kwargs = set()

        missing_kwargs = []
        for name, parameter in signature.parameters.items():
            if name == "self" or parameter.default is inspect._empty or parameter.default is None:
                continue

            annotation = choice.__init__.__annotations__.get(name)

            if name in _SKIP_NAMES or annotation in _SKIP_ANNOTATIONS:
                continue
            # don't worry about functions because they can't be specified by JSON.
            # Could make a better mo
            # later could extend for other non-JSON valid types
            if parameter.default and inspect.isfunction(parameter.default):
                continue

            if required_kwargs is not None and name not in required_kwargs:
                continue
            if name not in kwargs_value and name not in allowed_missing_kwargs:
                missing_kwargs.append((name, annotation, parameter.default))
        if missing_kwargs:
            _x = "\n".join(
                f"    {name}: default: {default}, type: {annotation}" for name, annotation, default in missing_kwargs
            )
            errors.append(f"Missing {kwargs_key} for {choice}:\n{_x}")

        if extraneous_kwargs or missing_kwargs:
            return None

        return value

    _check(
        pipeline,
        "model",
        model_resolver.lookup_dict,
        normalize=True,
        check_kwargs=True,
    )
    _check(
        pipeline,
        "dataset",
        dataset_resolver.lookup_dict,
        normalize=False,
        check_kwargs=False,
    )
    _check(
        pipeline,
        "optimizer",
        optimizer_resolver.lookup_dict,
        normalize=True,
        check_kwargs=True,
        required_kwargs={"lr"},
    )
    _check(
        pipeline,
        "loss",
        loss_resolver.lookup_dict,
        normalize=True,
        suffix=loss_resolver.suffix,
        check_kwargs=True,
    )
    _check(
        pipeline,
        "regularizer",
        regularizer_resolver.lookup_dict,
        normalize=True,
        suffix=regularizer_resolver.suffix,
        check_kwargs=True,
        required=False,
        allowed_missing_kwargs={"dim"},
    )

    training_loop = _check(
        pipeline,
        "training_loop",
        training_loop_resolver.lookup_dict,
        normalize=True,
        suffix=training_loop_resolver.suffix,
        check_kwargs=False,
    )

    if training_loop == "slcwa":
        _check(
            pipeline,
            "negative_sampler",
            negative_sampler_resolver.lookup_dict,
            normalize=True,
            suffix=negative_sampler_resolver.suffix,
            check_kwargs=True,
        )

    # todo: read from config instead
    evaluator_cls = RankBasedEvaluator
    try:
        normalize_flattened_metric_results(
            configuration.get("results", {}), metric_result_cls=evaluator_cls.metric_result_cls
        )
    except ValueError as error:
        errors.append(f"error in parsing results: {error}")

    return errors
