"""Dtype-based schemas and bounded conversion for PostgreSQL COPY."""

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from importlib import import_module
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import pandas as pd
import sqlalchemy as sa
from pandas.api import types as pt
from shapely import set_srid, to_wkb
from sqlalchemy.dialects import postgresql

from cfc_dagster_utils._optional import raise_optional_dependency_error

if TYPE_CHECKING:
    import numpy as np
    from pyproj import CRS

try:
    from geoalchemy2 import Geometry
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="geoalchemy2",
        dependency_name="geoalchemy2",
        extra="postgres",
    )


NUMERIC_SQL_TYPES: dict[tuple[str, int], sa.types.TypeEngine] = {
    ("i", 1): sa.SmallInteger(),
    ("i", 2): sa.SmallInteger(),
    ("i", 4): sa.Integer(),
    ("i", 8): sa.BigInteger(),
    ("u", 1): sa.SmallInteger(),
    ("u", 2): sa.Integer(),
    ("u", 4): sa.BigInteger(),
    ("u", 8): sa.Numeric(20, 0),
    ("f", 2): sa.REAL(),
    ("f", 4): sa.REAL(),
    ("f", 8): sa.Double(),
}


def text_value(value: object) -> str:
    return str(value)


def is_date_only(value: object) -> bool:
    return isinstance(value, date) and not isinstance(value, datetime)


def date_value(value: object) -> object:
    if not is_date_only(value):
        msg = "Expected a date-only scalar"
        raise TypeError(msg)
    return value


def is_date_column(series: pd.Series) -> bool:
    dtype = series.dtype
    if isinstance(dtype, pd.ArrowDtype):
        return import_module("pyarrow.types").is_date(dtype.pyarrow_dtype)
    if not pt.is_object_dtype(dtype):
        return False

    found_date = False
    for value in series:
        if is_date_only(value):
            found_date = True
        elif not pt.is_scalar(value) or not pd.isna(value):
            return False
    return found_date


def timestamp_value(value: object) -> object:
    if not isinstance(value, datetime):
        msg = "Expected a datetime scalar"
        raise TypeError(msg)
    return pd.Timestamp(value).as_unit("us").to_pydatetime()


def duration_value(value: object) -> int:
    if not isinstance(value, timedelta):
        msg = "Expected a timedelta scalar"
        raise TypeError(msg)
    return pd.Timedelta(value).value


@dataclass(frozen=True)
class Column:
    name: str
    sql_type: sa.types.TypeEngine
    convert: Callable[[Any], object]
    srid: int | None = None
    timezone: str | timedelta | tzinfo | None = None
    crs: "CRS | None" = None


def geometry_srid(series: gpd.GeoSeries) -> int:
    if series.crs is not None:
        # An approximate authority match can label unchanged coordinates incorrectly.
        srid = series.crs.to_epsg(min_confidence=100)
        if srid is not None:
            return srid
        authority = series.crs.to_authority(auth_name="ESRI", min_confidence=100)
        if authority is not None:
            return int(authority[1])
    warnings.warn(
        f"Column {series.name!r}: CRS has no authority identifier; writing SRID 0",
        UserWarning,
        stacklevel=2,
    )
    return 0


def numeric_column(name: str, series: pd.Series) -> Column:
    dtype = series.dtype
    sql_type = NUMERIC_SQL_TYPES.get((dtype.kind, getattr(dtype, "itemsize", None)))
    if sql_type is None:
        msg = f"Column {name!r}: unsupported numeric dtype {dtype}"
        raise TypeError(msg)
    convert = float if pt.is_float_dtype(dtype) else int
    return Column(name, sql_type, convert)


def _timezone_key(zone: str | tzinfo | None) -> str | timedelta | tzinfo | None:
    if isinstance(zone, str):
        # Arrow stores zone names and fixed offsets as strings.
        zone = pd.DatetimeTZDtype(tz=zone).tz
    if zone is None:
        return None
    # Only fixed zones have a date-independent offset. For regional zones,
    # compare the IANA key across zoneinfo and pytz, preserving DST rules.
    offset = zone.utcoffset(None)
    if offset is not None:
        return offset
    return getattr(zone, "key", None) or getattr(zone, "zone", None) or zone


def temporal_column(name: str, series: pd.Series) -> Column | None:
    dtype = series.dtype
    if is_date_column(series):
        return Column(name, sa.Date(), date_value)
    if pt.is_datetime64_any_dtype(dtype):
        timezone = getattr(dtype, "tz", None)
        if timezone is None:
            timezone = getattr(getattr(dtype, "pyarrow_dtype", None), "tz", None)
        return Column(
            name,
            sa.TIMESTAMP(timezone=timezone is not None),
            timestamp_value,
            timezone=_timezone_key(timezone),
        )
    if pt.is_timedelta64_dtype(dtype):
        return Column(name, sa.BigInteger(), duration_value)
    return None


def column_spec(name: str, series: pd.Series) -> Column:
    dtype = series.dtype
    if isinstance(dtype, gpd.array.GeometryDtype):
        geometry = gpd.GeoSeries(series)
        return Column(
            name,
            Geometry(geometry_type=None, srid=-1, spatial_index=False),
            text_value,
            srid=geometry_srid(geometry),
            crs=geometry.crs,
        )
    temporal = temporal_column(name, series)
    if temporal is not None:
        return temporal
    if (
        isinstance(dtype, (pd.StringDtype, pd.CategoricalDtype))
        or pt.is_object_dtype(dtype)
        or pt.is_string_dtype(dtype)
    ):
        return Column(name, sa.Text(), text_value)
    if pt.is_bool_dtype(dtype):
        return Column(name, sa.Boolean(), bool)
    if pt.is_integer_dtype(dtype) or pt.is_float_dtype(dtype):
        return numeric_column(name, series)
    msg = f"Column {name!r}: unsupported dtype {dtype}"
    raise TypeError(msg)


@contextmanager
def error_note(note: str) -> Iterator[None]:
    try:
        yield
    except BaseException as error:
        error.add_note(note)
        raise


def frame_columns(frame: pd.DataFrame) -> list[Column]:
    if len(frame.columns) == 0:
        msg = "PostgreSQL outputs require at least one column"
        raise ValueError(msg)
    if not frame.columns.is_unique or any(
        not isinstance(name, str) or not name.strip() for name in frame.columns
    ):
        msg = "PostgreSQL outputs require unique, nonempty string column names"
        raise ValueError(msg)
    columns = []
    for name, series in frame.items():
        with error_note(f"Column {name!r}"):
            columns.append(column_spec(str(name), series))
    return columns


def validate_batch(frame: pd.DataFrame, columns: list[Column]) -> None:
    for index, (expected, actual) in enumerate(zip_longest(columns, frame.columns), 1):
        if expected and isinstance(actual, str) and actual == expected.name:
            continue
        msg = "Batch column names and order must match the first frame"
        error = ValueError(msg)
        if expected:
            error.add_note(f"Expected column {expected.name!r} at position {index}")
        elif isinstance(actual, str):
            error.add_note(f"Unexpected column {actual!r} at position {index}")
        raise error
    dialect = postgresql.dialect()
    for expected, (_, series) in zip(columns, frame.items(), strict=True):
        with error_note(f"Column {expected.name!r}"):
            is_geometry = isinstance(series.dtype, gpd.array.GeometryDtype)
            if is_geometry != (expected.srid is not None):
                msg = f"Column {expected.name!r}: incompatible batch geometry type"
                raise ValueError(msg)
            if is_geometry:
                # GeoPandas stores normalized CRSs. Equality respects axis order,
                # even when two different CRSs would both resolve to SRID 0.
                if gpd.GeoSeries(series).crs != expected.crs:
                    msg = f"Column {expected.name!r}: incompatible batch CRS"
                    raise ValueError(msg)
                continue
            current = column_spec(expected.name, series)
            if (
                expected.convert is not current.convert
                or expected.timezone != current.timezone
                or expected.sql_type.compile(dialect=dialect)
                != current.sql_type.compile(dialect=dialect)
            ):
                msg = f"Column {expected.name!r}: incompatible batch type or time zone"
                raise ValueError(msg)


def _geometry_ewkb(geometries: "np.ndarray", srid: int) -> "np.ndarray":
    # Shapely writes rings as LineStrings. Rebuilding them can lose Z or M.
    return to_wkb(set_srid(geometries, srid), hex=True, include_srid=True)


def bulk_rows(
    batch: pd.DataFrame, columns: list[Column]
) -> Iterator[tuple[object, ...]]:
    # Own the slice before replacing geometry values, even for a single column.
    data = batch.to_numpy(dtype=object, copy=True, na_value=None)
    for index, column in enumerate(columns):
        if column.srid is None:
            continue
        with error_note(f"Column {column.name!r}"):
            data[:, index] = _geometry_ewkb(data[:, index], column.srid)
    yield from map(tuple, data)


def converted_rows(
    batch: pd.DataFrame, columns: list[Column]
) -> Iterator[tuple[object, ...]]:
    # Construct this frame only from a bounded slice. Never mutate the caller's frame.
    data = pd.DataFrame(batch, copy=True)
    for column in columns:
        if column.srid is None:
            continue
        with error_note(f"Column {column.name!r}"):
            data[column.name] = _geometry_ewkb(
                batch[column.name].to_numpy(), column.srid
            )
    for row in data.itertuples(index=False, name=None):
        values = []
        for value, column in zip(row, columns, strict=True):
            try:
                values.append(convert_value(value, column))
            except BaseException as error:
                error.add_note(f"Column {column.name!r}")
                raise
        yield tuple(values)


def convert_value(value: object, column: Column) -> object:
    if not pt.is_scalar(value) or pt.is_complex(value):
        msg = f"Column {column.name!r}: unsupported value type {type(value).__name__}"
        raise TypeError(msg)
    if pd.isna(value):
        return None
    return column.convert(value)
