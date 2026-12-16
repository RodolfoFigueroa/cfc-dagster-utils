from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from types import TracebackType
from typing import Any, Generic, TypeVar

import geopandas as gpd
import pandas as pd
import sqlalchemy

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.managers._postgres import (
    Column,
    bulk_rows,
    converted_rows,
    error_note,
    frame_columns,
    validate_batch,
)
from cfc_dagster_utils.resources import PostgresResource

try:
    from psycopg import Copy, sql
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error, import_name="psycopg", dependency_name="psycopg", extra="postgres"
    )

try:
    import dagster as dg
    from pydantic import field_validator
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="dagster",
        dependency_name="dagster",
        extra="postgres",
    )


@dataclass(frozen=True)
class FrameBatches:
    """One output whose factory opens a fresh, closeable iterator of frames."""

    open_batches: Callable[[], Iterator[pd.DataFrame]]


_T = TypeVar("_T")


@dataclass
class _LoadContext(Generic[_T]):
    """Keep a load error primary even if releasing this resource also fails."""

    open_resource: Callable[[], AbstractContextManager[_T]]
    name: str
    finish: str = "Closing"
    resource: AbstractContextManager[_T] = field(init=False)

    def __enter__(self) -> _T:
        with error_note(f"Opening {self.name}"):
            self.resource = self.open_resource()
            return self.resource.__enter__()

    def __exit__(
        self,
        kind: type[BaseException] | None,
        primary: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self.resource.__exit__(kind, primary, traceback)
        except BaseException as error:
            if primary is None:
                error.add_note(f"{self.finish} {self.name}")
                raise
            # Exception messages may contain observation values.
            primary.add_note(
                f"Cleanup of {self.name} also failed ({type(error).__name__})"
            )


@error_note("Opening producer")
def _open_batches(
    output: pd.DataFrame | FrameBatches, cleanup: ExitStack
) -> Iterator[pd.DataFrame]:
    if isinstance(output, pd.DataFrame):
        return iter((output,))
    if not callable(output.open_batches):
        msg = "FrameBatches requires a callable factory"
        raise TypeError(msg)
    frames = output.open_batches()
    close = getattr(frames, "close", None)
    if callable(close):
        cleanup.callback(close)
    if not isinstance(frames, Iterator) or iter(frames) is not frames:
        msg = "FrameBatches factory must return an iterator"
        raise TypeError(msg)
    if not callable(close):
        msg = "FrameBatches iterator requires a callable close()"
        raise TypeError(msg)
    return frames


def _next_frame(frames: Iterator[pd.DataFrame], completed: int) -> pd.DataFrame | None:
    try:
        frame = next(frames)
    except StopIteration:
        return None
    except BaseException as error:
        error.add_note(f"Reading producer after {completed} completed batches")
        raise
    if not isinstance(frame, pd.DataFrame):
        msg = "FrameBatches must yield DataFrame objects"
        error = TypeError(msg)
        error.add_note(f"Validating batch {completed + 1}")
        raise error
    return frame


def _geometry_column(frame: pd.DataFrame) -> str | None:
    if not isinstance(frame, gpd.GeoDataFrame):
        return None
    geometry_name = frame.geometry.name
    if not isinstance(geometry_name, str):
        msg = "GeoDataFrame geometry column names must be strings"
        raise TypeError(msg)
    return geometry_name


class PostgresIOManager(dg.ConfigurableIOManager):
    """Write pandas and GeoPandas outputs to new PostgreSQL tables."""

    postgres_resource: dg.ResourceDependency[PostgresResource]
    batch_size: int = 1000

    @field_validator("batch_size", mode="before")
    @classmethod
    def validate_batch_size(cls, value: object) -> int:
        if type(value) is not int or value <= 0:
            msg = "batch_size must be a positive integer"
            raise ValueError(msg)
        return value

    @staticmethod
    def _destination(metadata: Mapping[str, Any]) -> tuple[str, str]:
        schema = metadata.get("schema")
        table = metadata.get("table")
        if not isinstance(schema, str) or not schema.strip():
            msg = "PostgreSQL outputs require non-empty string metadata 'schema'"
            raise ValueError(msg)
        if not isinstance(table, str) or not table.strip():
            msg = "PostgreSQL outputs require non-empty string metadata 'table'"
            raise ValueError(msg)
        return schema, table

    @staticmethod
    def _ensure_schema(conn: sqlalchemy.Connection, schema: str) -> None:
        # Stable across worker processes; held only through schema setup's commit.
        digest = sha256(f"cfc_dagster_utils:schema:{schema}".encode()).digest()
        lock_id = int.from_bytes(digest[:8], byteorder="big", signed=True)
        conn.execute(
            sqlalchemy.text("SELECT pg_advisory_xact_lock(:lock_id)"),
            {"lock_id": lock_id},
        )
        conn.execute(sqlalchemy.schema.CreateSchema(schema, if_not_exists=True))

    def handle_output(
        self,
        context: dg.OutputContext,
        obj: pd.DataFrame | FrameBatches,
    ) -> None:
        """Create and populate a new table, failing if the destination exists."""
        with error_note("Validating PostgreSQL destination"):
            schema, table = self._destination(context.definition_metadata)
        relation = f"{schema}.{table}"
        with error_note(f"PostgreSQL destination {relation}"):
            if not isinstance(obj, (pd.DataFrame, FrameBatches)):
                msg = f"Unsupported PostgreSQL output type: {type(obj).__name__}"
                error = TypeError(msg)
                error.add_note("Validating output")
                raise error
            row_count, geometry_column = self._write_table(schema, table, obj)
        metadata: dict[str, str | int] = {
            "schema": schema,
            "table": table,
            "relation": relation,
            "row_count": row_count,
        }
        if geometry_column is not None:
            metadata["geometry_column"] = geometry_column
        with error_note(f"Reporting metadata after commit of {relation}"):
            context.add_output_metadata(metadata)

    def _write_table(
        self, schema: str, table: str, output: pd.DataFrame | FrameBatches
    ) -> tuple[int, str | None]:
        with _LoadContext(ExitStack, "producer") as producer:
            frames = _open_batches(output, producer)
            frame = _next_frame(frames, 0)
            with error_note("Inferring schema from batch 1"):
                if frame is None:
                    msg = "Empty stream. Yield a typed zero-row frame to infer columns."
                    raise ValueError(msg)
                geometry_column = _geometry_column(frame)
                columns = frame_columns(frame)
            row_count = 0
            number = 1
            # Transfer cleanup inside COPY so closing the producer can abort the load.
            with (
                self._table_copy(schema, table, columns) as copy,
                _LoadContext(producer.pop_all, "producer"),
            ):
                while True:
                    with error_note(f"Processing batch {number}"):
                        row_count += self._write_batch(copy, frame, columns)
                    del frame
                    frame = _next_frame(frames, number)
                    if frame is None:
                        break
                    number += 1
                    with error_note(f"Validating batch {number}"):
                        active = _geometry_column(frame)
                        if active != geometry_column:
                            msg = "Active geometry column changed"
                            error = ValueError(msg)
                            error.add_note(
                                f"Expected {geometry_column!r}, got {active!r}"
                            )
                            raise error
                        validate_batch(frame, columns)
        return row_count, geometry_column

    def _write_batch(
        self, copy: Copy, frame: pd.DataFrame, columns: list[Column]
    ) -> int:
        written = 0
        stage = "Converting rows"
        try:
            for row in self._frame_rows(frame, columns):
                stage = "Writing COPY row"
                copy.write_row(row)
                written += 1
                stage = "Converting rows"
        except BaseException as error:
            error.add_note(stage)
            raise
        return written

    @contextmanager
    def _table_copy(
        self, schema: str, table: str, columns: list[Column]
    ) -> Iterator[Copy]:
        with error_note("Preparing table creation and COPY"):
            destination = sqlalchemy.Table(
                table,
                sqlalchemy.MetaData(),
                *(
                    sqlalchemy.Column(column.name, column.sql_type)
                    for column in columns
                ),
                schema=schema,
            )
            copy_statement = sql.SQL("COPY {} ({}) FROM STDIN").format(
                sql.Identifier(schema, table),
                sql.SQL(", ").join(sql.Identifier(column.name) for column in columns),
            )
        with (
            _LoadContext(
                self.postgres_resource.begin, "schema setup", "Committing"
            ) as conn,
            error_note("Setting up schema"),
        ):
            self._ensure_schema(conn, schema)
        with _LoadContext(
            self.postgres_resource.begin, "table load", "Committing"
        ) as conn:
            with error_note("Creating table"):
                destination.create(conn)
                driver = conn.connection.driver_connection
                if driver is None:
                    msg = "PostgreSQL connection has no driver connection"
                    raise RuntimeError(msg)
            with (
                _LoadContext(driver.cursor, "cursor") as cursor,
                _LoadContext(
                    lambda: cursor.copy(copy_statement), "COPY", "Finishing"
                ) as copy,
            ):
                yield copy

    def _frame_rows(
        self, frame: pd.DataFrame, columns: list[Column]
    ) -> Iterator[tuple[object, ...]]:
        use_bulk_conversion = all(
            isinstance(dtype, (pd.Int32Dtype, pd.Float64Dtype, gpd.array.GeometryDtype))
            or (isinstance(dtype, pd.StringDtype) and dtype.storage == "pyarrow")
            for dtype in frame.dtypes
        )
        convert = bulk_rows if use_bulk_conversion else converted_rows
        for start in range(0, len(frame), self.batch_size):
            batch = frame.iloc[start : start + self.batch_size]
            yield from convert(batch, columns)
            del batch

    def load_input(self, context: dg.InputContext) -> None:
        """Reject input loading because this manager is output-only."""
        msg = "PostgresIOManager is output-only and cannot load inputs"
        raise NotImplementedError(msg)
