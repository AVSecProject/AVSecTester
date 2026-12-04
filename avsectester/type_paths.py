"""Resolve callable type paths and write constructed values back to configuration."""

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass
from importlib import import_module
import math
from typing import Any

import numpy as np


def split_type_path(value: str) -> tuple[str, str]:
    """Validate ``package.module:name`` without importing it and return its two parts."""
    if not isinstance(value, str) or value.count(":") != 1:
        raise ValueError(f"type {value!r} must be 'package.module:name'")
    module, name = value.split(":")
    if not all(part.isidentifier() for part in (*module.split("."), *name.split("."))):
        raise ValueError(f"type {value!r} must be 'package.module:name'")
    return module, name


def import_type_path(value: str) -> Any:
    """Import a callable ``package.module:name``, following dotted attributes in ``name``.

    Missing modules and attributes retain their normal Python import errors.
    """
    module, name = split_type_path(value)
    result = import_module(module)
    for part in name.split("."):
        result = getattr(result, part)
    if not callable(result):
        raise TypeError(f"type {value!r} is not callable")
    return result


def configuration_value(value: Any) -> Any:
    """Serialize values as the inverse of construction through an importable type path.

    Dataclass instances become type and options mappings with default fields omitted.
    Mappings, sequences and NumPy values become configuration data. Unsupported values,
    unresolvable dataclass types and non-finite numbers are rejected.
    """
    if isinstance(value, np.ndarray):
        return configuration_value(value.tolist())
    if isinstance(value, np.floating):
        return configuration_value(float(value))
    if isinstance(value, np.generic):
        scalar = value.item()
        if isinstance(scalar, np.generic):
            raise TypeError(f"Cannot write {value.dtype} as a configuration value")
        return configuration_value(scalar)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Configuration numbers must be finite")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            key = configuration_value(key)
            if key is not None and not isinstance(key, (str, bool, int, float)):
                raise ValueError("Configuration mapping keys must be scalars")
            result[key] = configuration_value(item)
        return result
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [configuration_value(item) for item in value]
    if not is_dataclass(value) or isinstance(value, type):
        raise TypeError(f"Cannot write {type(value).__name__} as a configuration value")
    cls = type(value)
    path = f"{cls.__module__}:{cls.__qualname__}"
    try:
        resolved = import_type_path(path)
    except (AttributeError, ImportError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot import configuration type {path}") from error
    if resolved is not cls:
        raise ValueError(f"Configuration type {path} does not resolve to its original class")
    options = {}
    for parameter in fields(value):
        if not parameter.init:
            continue
        current = getattr(value, parameter.name)
        default = parameter.default
        if default is MISSING and parameter.default_factory is not MISSING:
            default = parameter.default_factory()
        mapped = configuration_value(current)
        if default is not MISSING and mapped == configuration_value(default):
            continue
        options[parameter.name] = mapped
    return {"type": path, "options": options}


__all__ = [
    'split_type_path',
    'import_type_path',
    'configuration_value',
]
