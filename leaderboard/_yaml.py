"""Read YAML documents and validate their basic value types."""

from __future__ import annotations

from collections.abc import Collection, Hashable
from pathlib import Path
import re
from typing import Any

import yaml  # type: ignore[import-untyped]


class _UniqueKeysLoader(yaml.SafeLoader):
    """Reject repeated explicit keys before constructing a mapping. Merge keys can be overridden."""

    def construct_mapping(self, node: yaml.Node, deep: bool = False) -> dict[Any, Any]:
        if isinstance(node, yaml.MappingNode):
            keys: set[Hashable] = set()
            for key_node, _ in node.value:
                merge = key_node.tag == "tag:yaml.org,2002:merge"
                key = key_node.value if merge else self.construct_object(key_node, deep=deep)
                if isinstance(key, Hashable):
                    if key in keys:
                        raise yaml.constructor.ConstructorError(
                            "while constructing a mapping", node.start_mark,
                            f"duplicate mapping key {key_node.value!r}", key_node.start_mark,
                        )
                    keys.add(key)
        return super().construct_mapping(node, deep=deep)


class YamlFile:
    """Validate YAML values with errors that identify the file and field."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def error(self, field: str, message: str) -> ValueError:
        return ValueError(f"{self.path}: {field}: {message}")

    def read(self) -> Any:
        try:
            with self.path.open(encoding="utf-8") as stream:
                return yaml.load(stream, Loader=_UniqueKeysLoader)
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise self.error("YAML", str(error)) from error

    def mapping(
        self, value: Any, field: str, *, required: set[str] | None = None,
        optional: Collection[str] = (),
    ) -> dict[str, Any]:
        if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
            raise self.error(field, "expected a mapping with string keys")
        if required is not None:
            unknown = value.keys() - required - set(optional)
            if unknown:
                raise self.error(field, f"unknown fields {sorted(unknown)}")
            missing = required - value.keys()
            if missing:
                raise self.error(field, f"missing required fields {sorted(missing)}")
        return value

    def sequence(self, value: Any, field: str, *, nonempty: bool = False) -> list[Any]:
        if not isinstance(value, list) or (nonempty and not value):
            expected = "a nonempty list" if nonempty else "a list"
            raise self.error(field, f"expected {expected}")
        return value

    def text(self, value: Any, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise self.error(field, "expected a nonempty string")
        return value

    def texts(self, value: Any, field: str, *, nonempty: bool = False) -> tuple[str, ...]:
        items = self.sequence(value, field, nonempty=nonempty)
        return tuple(self.text(item, f"{field}[{i}]") for i, item in enumerate(items))

    def identifier(self, value: Any, field: str) -> str:
        name = self.text(value, field)
        if re.fullmatch(r"[a-z0-9_]+", name) is None:
            raise self.error(field, "expected only lowercase letters, digits and underscores")
        return name

    def positive_integer(self, value: Any, field: str) -> int:
        if type(value) is not int or value < 1:
            raise self.error(field, "expected a positive integer")
        return value

    def choice(self, value: Any, field: str, choices: Collection[str]) -> str:
        name = self.text(value, field)
        if name not in choices:
            raise self.error(field, f"unknown value {name!r}, expected one of {sorted(choices)}")
        return name
