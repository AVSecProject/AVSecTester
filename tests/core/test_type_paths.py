"""Explicit callable paths support resolution and configuration write-back."""

from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path

import numpy as np
import pytest

from avsectester.type_paths import configuration_value, import_type_path, split_type_path


def test_import_type_path():
    assert import_type_path("pathlib:Path") is Path
    assert import_type_path("math:sqrt") is math.sqrt
    assert import_type_path("datetime:datetime.fromisoformat")("2026-10-22") == datetime(2026, 10, 22)
    with pytest.raises(TypeError, match="is not callable"):
        import_type_path("math:pi")


def test_split_type_path():
    assert split_type_path("datetime:datetime.fromisoformat") == ("datetime", "datetime.fromisoformat")
    assert split_type_path("uninstalled_package.types:Holder.Nested") == (
        "uninstalled_package.types", "Holder.Nested")
    with pytest.raises(ValueError, match="package.module:name"):
        split_type_path("datetime.datetime")
    with pytest.raises(ValueError, match="package.module:name"):
        split_type_path("datetime:datetime..now")


@dataclass
class ArrayOption:
    values: np.ndarray
    gain: float = 1.0


def test_configuration_value():
    option = ArrayOption(np.array([[1., 2.], [3., 4.]]))
    assert configuration_value(option) == {
        "type": f"{__name__}:ArrayOption",
        "options": {"values": [[1., 2.], [3., 4.]]},
    }

    @dataclass
    class LocalOption:
        gain: float = 1.0

    with pytest.raises(ValueError, match="Cannot import configuration type"):
        configuration_value(LocalOption())
    with pytest.raises(ValueError, match="Configuration numbers must be finite"):
        configuration_value(ArrayOption(np.array([np.inf])))
