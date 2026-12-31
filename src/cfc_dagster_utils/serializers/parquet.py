"""Read complete DataFrames and validate Parquet candidates before publication."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import geopandas as gpd
import pandas as pd
from geopandas.io.arrow import _geopandas_to_arrow

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.frames import FrameBatches
from cfc_dagster_utils.serializers._candidate import validate_candidate

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="pyarrow",
        dependency_name="pyarrow",
        extra="parquet",
    )


def _matches_footer_schema(actual: pa.Schema, expected: pa.Schema) -> bool:
    if actual.pandas_metadata != expected.pandas_metadata:
        return False
    if actual.equals(expected):
        return True
    # PyArrow restores large_string dictionary values as string in Parquet.
    # Preserve the dictionary's index width, ordering and field attributes.
    for i, field in enumerate(expected):
        dtype = field.type
        if pa.types.is_dictionary(dtype) and pa.types.is_large_string(dtype.value_type):
            restored = pa.dictionary(
                dtype.index_type, pa.string(), ordered=dtype.ordered
            )
            expected = expected.set(i, field.with_type(restored))
    return actual.equals(expected)


def _validate_footer(path: Path, schema: pa.Schema, row_count: int) -> pa.Schema:
    """Check the footer without decoding row groups and return its Arrow schema."""
    validate_candidate(path)
    footer = pq.read_metadata(path)
    actual = footer.schema.to_arrow_schema()
    if not _matches_footer_schema(actual, schema):
        msg = "Parquet footer schema differs from the expected schema"
        raise ValueError(msg)
    if footer.num_rows != row_count:
        msg = f"Expected {row_count} Parquet rows, found {footer.num_rows}"
        raise ValueError(msg)
    geo = (schema.metadata or {}).get(b"geo")
    if geo is not None and (
        (footer.metadata or {}).get(b"geo") != geo
        or (actual.metadata or {}).get(b"geo") != geo
        or any(
            actual.field(name).metadata != schema.field(name).metadata
            for name in json.loads(geo)["columns"]
        )
    ):
        msg = "GeoParquet geometry metadata differs from the expected schema"
        raise ValueError(msg)
    return actual


def _geo_table(value: pd.DataFrame, *, index: bool, batch: bool = False) -> pa.Table:
    if not isinstance(value, gpd.GeoDataFrame) or value.active_geometry_name is None:
        msg = "GeoParquet output must be a GeoDataFrame with active geometry"
        raise TypeError(msg)

    # GeoDataFrame.to_arrow omits the file-level GeoParquet metadata. Use the
    # conversion behind GeoDataFrame.to_parquet to encode the geometries once.
    table = _geopandas_to_arrow(value, index=index, geometry_encoding="WKB")
    metadata = table.schema.metadata
    geo = json.loads(metadata[b"geo"])
    columns = geo["columns"]
    names = set(value.columns[value.dtypes == "geometry"])
    if (
        geo["primary_column"] != value.active_geometry_name
        or value.active_geometry_name not in names
        or columns.keys() != names
        or any(
            column["encoding"] != "WKB" or value[name].crs != column["crs"]
            for name, column in columns.items()
        )
    ):
        msg = "GeoParquet geometry definitions or CRS differ from the GeoDataFrame"
        raise ValueError(msg)
    if batch:
        # The first batch sets the file schema before later extents or types are known.
        for column in columns.values():
            column["geometry_types"] = []
            column.pop("bbox", None)
        metadata[b"geo"] = json.dumps(geo).encode()
        return table.replace_schema_metadata(metadata)
    return table


def _categorical_dtypes(
    frame: pd.DataFrame, *, index: bool
) -> dict[int, pd.CategoricalDtype]:
    """Keep the category labels and ordering omitted from Arrow schema metadata."""
    dtypes = list(frame.dtypes)
    if index:
        axis = frame.index
        levels = axis.levels if isinstance(axis, pd.MultiIndex) else [axis]
        dtypes.extend(level.dtype for level in levels)
    return {
        i: dtype
        for i, dtype in enumerate(dtypes)
        if isinstance(dtype, pd.CategoricalDtype)
    }


def _check_inferred_null(field: pa.Field, dtype_name: str, number: int) -> None:
    # Arrow can store the null, but pandas reads a NumPy integer column with
    # nulls as float64 and may round large values from earlier batches.
    if not pa.types.is_integer(field.type):
        return
    dtype = pd.api.types.pandas_dtype(dtype_name)
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        return
    msg = (
        f"Parquet batch {number} introduces nulls in integer column "
        f"{field.name!r}. Declare a nullable integer dtype in the first batch."
    )
    raise ValueError(msg)


def _check_batch(table: pa.Table, schema: pa.Schema, number: int) -> pa.Table:
    """Only an inferred null column can borrow its type from the first batch."""
    actual = table.schema
    if actual.equals(schema, check_metadata=True):
        return table
    if actual.names == schema.names and pa.null() in actual.types:
        pandas = actual.pandas_metadata
        for i, field in enumerate(actual):
            if pa.types.is_null(field.type):
                expected = schema.field(i)
                column = schema.pandas_metadata["columns"][i]
                if table.num_rows:
                    _check_inferred_null(expected, column["numpy_type"], number)
                table = table.set_column(
                    i, expected, table.column(i).cast(expected.type)
                )
                pandas["columns"][i] = column
        metadata = table.schema.metadata
        metadata[b"pandas"] = json.dumps(pandas).encode()
        table = table.replace_schema_metadata(metadata)
        if table.schema.equals(schema, check_metadata=True):
            return table
    msg = f"Parquet batch {number} schema differs from the first batch"
    raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class _ParquetOptions:
    compression: str | None = "snappy"
    index: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.index, bool):
            msg = "index must be a boolean"
            raise TypeError(msg)
        if self.compression is not None:
            if not isinstance(self.compression, str):
                msg = "compression must be a string or None"
                raise TypeError(msg)
            if self.compression.lower() not in {
                "snappy",
                "gzip",
                "brotli",
                "lz4",
                "lz4_raw",
                "zstd",
                "none",
            }:
                msg = f"Unsupported Parquet compression {self.compression!r}"
                raise ValueError(msg)

    def _write_batches(
        self,
        value: FrameBatches,
        path: Path,
        convert: Callable[[pd.DataFrame], pa.Table],
    ) -> None:
        with value.open() as frames:
            frame = next(frames)
            rows = len(frame)
            first = convert(frame)
            schema = first.schema
            categories = _categorical_dtypes(frame, index=self.index)
            with pq.ParquetWriter(path, schema, compression=self.compression) as writer:
                writer.write_table(first)
                del first, frame
                number = 1
                for frame in frames:
                    number += 1
                    # An inferred null has no declared dtype. _check_batch handles it.
                    declared = _categorical_dtypes(frame, index=self.index)
                    if not declared.items() <= categories.items():
                        msg = f"Parquet batch {number} schema differs (categories)"
                        raise ValueError(msg)
                    writer.write_table(_check_batch(convert(frame), schema, number))
                    rows += len(frame)
                    del frame
        _validate_footer(path, schema, rows)


@dataclass(frozen=True, kw_only=True)
class ParquetSerializer(_ParquetOptions):
    """Store pandas frames with optional physical index columns."""

    _format: ClassVar[str] = "parquet"
    default_extension: ClassVar[str] = ".parquet"

    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_parquet(path, engine="pyarrow")

    def write(self, value: pd.DataFrame | FrameBatches, path: Path) -> None:
        if isinstance(value, FrameBatches):
            # Share the data and axes without carrying batch-local attrs into the file.
            self._write_batches(
                value,
                path,
                lambda frame: pa.Table.from_pandas(
                    pd.DataFrame(frame, copy=False), preserve_index=self.index
                ),
            )
            return
        if not isinstance(value, pd.DataFrame):
            msg = "Parquet output must be a pandas DataFrame or FrameBatches"
            raise TypeError(msg)
        table = pa.Table.from_pandas(value, preserve_index=self.index)
        pq.write_table(table, path, compression=self.compression)
        _validate_footer(path, table.schema, len(value))


@dataclass(frozen=True, kw_only=True)
class GeoParquetSerializer(_ParquetOptions):
    """Store GeoDataFrames with WKB geometries and their individual CRSs."""

    _format: ClassVar[str] = "geoparquet"
    default_extension: ClassVar[str] = ".geoparquet"

    def read(self, path: Path) -> gpd.GeoDataFrame:
        return gpd.read_parquet(path)

    def write(self, value: gpd.GeoDataFrame | FrameBatches, path: Path) -> None:
        if isinstance(value, FrameBatches):
            self._write_batches(
                value,
                path,
                lambda frame: _geo_table(frame, index=self.index, batch=True),
            )
            return
        table = _geo_table(value, index=self.index)
        pq.write_table(table, path, compression=self.compression)
        _validate_footer(path, table.schema, len(value))
