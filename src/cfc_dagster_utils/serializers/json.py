"""Read and write ordinary JSON values."""

import json
from math import isfinite
from pathlib import Path
from typing import ClassVar

from cfc_dagster_utils.serializers._candidate import validate_candidate


def _validate_value(value: object) -> None:
    # json.dump otherwise silently converts tuples and non-string object keys.
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                msg = "JSON object keys must be strings"
                raise TypeError(msg)
            _validate_value(item)
    elif isinstance(value, list):
        for item in value:
            _validate_value(item)
    elif (
        value is not None
        and not isinstance(value, (str, int))
        and not (isinstance(value, float) and isfinite(value))
    ):
        msg = f"Unsupported JSON value of type {type(value).__name__}"
        raise TypeError(msg)


class JSONSerializer:
    """Encode objects, arrays, strings, finite numbers, booleans and null."""

    _format: ClassVar[str] = "json"
    default_extension: ClassVar[str] = ".json"

    def read(self, path: Path) -> object:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

    def write(self, value: object, path: Path) -> None:
        _validate_value(value)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False)
        validate_candidate(path)
