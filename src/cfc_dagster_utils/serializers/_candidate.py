"""Checks and inexpensive metadata for files awaiting publication."""

import json
from importlib import import_module
from pathlib import Path

import geopandas as gpd
import pandas as pd

from cfc_dagster_utils.frames import FrameBatches


def validate_candidate(path: Path) -> None:
    """Test readability and reject empty files without decoding them."""
    with path.open("rb") as stream:
        if not stream.read(1):
            msg = "Serialized candidate is empty"
            raise ValueError(msg)


def output_metadata(
    serializer: object, value: object, path: Path, relative_path: str
) -> dict[str, str | int]:
    """Collect metadata before the candidate is moved or discarded."""
    cls = type(serializer)
    identifier = cls.__name__
    if cls.__module__.startswith("cfc_dagster_utils.serializers."):
        identifier = vars(cls).get("_format", identifier)
    metadata: dict[str, str | int] = {
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
        "format": identifier,
    }
    if isinstance(value, pd.DataFrame):
        metadata["row_count"] = len(value)
    elif (
        isinstance(value, FrameBatches)
        and cls.__module__ == "cfc_dagster_utils.serializers.parquet"
    ):
        footer = import_module("pyarrow.parquet").read_metadata(path)
        metadata["row_count"] = footer.num_rows
        if identifier == "geoparquet":
            metadata["geometry_column"] = json.loads(footer.metadata[b"geo"])[
                "primary_column"
            ]
    if isinstance(value, gpd.GeoDataFrame) and value.active_geometry_name is not None:
        metadata["geometry_column"] = str(value.active_geometry_name)
    return metadata
