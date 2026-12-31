"""Read and write Earth Engine expressions as JSON."""

import json
from pathlib import Path
from typing import ClassVar

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.serializers._candidate import validate_candidate

try:
    import ee
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="ee",
        dependency_name="earthengine-api",
        extra="earthengine",
    )


class EarthEngineSerializer:
    """Persist Earth Engine computed objects without evaluating them."""

    _format: ClassVar[str] = "earthengine"
    default_extension: ClassVar[str] = ".json"

    def read(self, path: Path) -> ee.ComputedObject:
        with path.open(encoding="utf-8") as stream:
            value = ee.deserializer.decode(json.load(stream))
        if not isinstance(value, ee.ComputedObject):
            msg = f"Expected ee.ComputedObject, decoded {type(value).__name__}"
            raise TypeError(msg)
        return value

    def write(self, value: ee.ComputedObject, path: Path) -> None:
        if not isinstance(value, ee.ComputedObject):
            msg = "Earth Engine output must be an ee.ComputedObject"
            raise TypeError(msg)
        path.write_text(value.serialize(), encoding="utf-8")
        validate_candidate(path)
