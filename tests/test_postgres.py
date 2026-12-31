from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, date, datetime, timedelta, timezone
from math import copysign
from unittest.mock import ANY, MagicMock, NonCallableMagicMock, patch
from uuid import uuid4

import dagster as dg
import geopandas as gpd
import pandas as pd
import pytest
import sqlalchemy
from geopandas.testing import assert_geodataframe_equal
from shapely import LinearRing, LineString, Point, Polygon, from_wkb, get_srid
from sqlalchemy.dialects import postgresql

from cfc_dagster_utils.frames import FrameBatches
from cfc_dagster_utils.managers import _postgres, postgres
from cfc_dagster_utils.managers._postgres import converted_rows, frame_columns
from cfc_dagster_utils.managers.postgres import PostgresIOManager
from cfc_dagster_utils.resources import PostgresResource

TEST_PASSWORD = uuid4().hex
SPECIAL_TEST_PASSWORD = f"p@{uuid4().hex}/:rd"


def _resource() -> PostgresResource:
    return PostgresResource(
        host="db.example",
        port=5432,
        user="user",
        password=TEST_PASSWORD,
        database="warehouse",
    )


def _output_context(metadata: dict[str, object] | None = None) -> MagicMock:
    context = MagicMock(spec=dg.OutputContext)
    context.definition_metadata = (
        metadata if metadata is not None else {"schema": "analytics", "table": "target"}
    )
    return context


def _writer(
    batch_size: int = 1000,
) -> tuple[PostgresIOManager, MagicMock, MagicMock, MagicMock]:
    manager = PostgresIOManager(postgres_resource=_resource(), batch_size=batch_size)
    conn = MagicMock(spec=sqlalchemy.Connection)
    conn.dialect = postgresql.dialect()
    transaction = MagicMock(spec=AbstractContextManager)
    transaction.__enter__.return_value = conn
    setup_conn = MagicMock(spec=sqlalchemy.Connection)
    setup_conn.dialect = postgresql.dialect()
    setup = MagicMock(spec=AbstractContextManager)
    setup.__enter__.return_value = setup_conn
    return manager, conn, transaction, setup


def _copy(conn: MagicMock) -> MagicMock:
    cursor = (
        conn.connection.driver_connection.cursor.return_value.__enter__.return_value
    )
    return cursor.copy.return_value.__enter__.return_value


@pytest.fixture(autouse=True)
def mock_ddl() -> Iterator[MagicMock]:
    with (
        patch.object(sqlalchemy.Table, "drop") as drop,
        patch.object(sqlalchemy.Table, "create", autospec=True) as create,
    ):
        yield create
        drop.assert_not_called()


def test_resource_builds_psycopg_url_and_disposes_engine() -> None:
    resource = PostgresResource(
        host="db.example",
        port=5432,
        user="user@tenant",
        password=SPECIAL_TEST_PASSWORD,
        database="warehouse",
    )
    engine = MagicMock(spec=sqlalchemy.Engine)
    with patch("sqlalchemy.create_engine", return_value=engine) as create_engine:
        resource.setup_for_execution(MagicMock())
    url = create_engine.call_args.args[0]
    assert isinstance(url, sqlalchemy.URL)
    assert url.drivername == "postgresql+psycopg"
    assert url.username == "user@tenant"
    assert url.password == SPECIAL_TEST_PASSWORD
    resource.teardown_after_execution(MagicMock())
    engine.dispose.assert_called_once_with()


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"schema": "analytics"},
        {"table": "target"},
        {"schema": "", "table": "target"},
        {"schema": "   ", "table": "target"},
        {"schema": 1, "table": "target"},
        {"schema": "analytics", "table": ""},
        {"schema": "analytics", "table": "   "},
        {"schema": "analytics", "table": 1},
    ],
)
def test_invalid_destination_does_not_connect(metadata: dict[str, object]) -> None:
    manager, _, _, _ = _writer()
    with (
        patch.object(PostgresResource, "begin") as begin,
        pytest.raises(ValueError, match="metadata"),
    ):
        manager.handle_output(_output_context(metadata), pd.DataFrame({"id": [1]}))
    begin.assert_not_called()


@pytest.mark.parametrize("names", [[], ["id", "id"], [""], [" "], [1]])
def test_invalid_columns_do_not_connect(names: list[object]) -> None:
    manager, _, _, _ = _writer()
    context = _output_context()
    with (
        patch.object(PostgresResource, "begin") as begin,
        pytest.raises(ValueError, match="column"),
    ):
        manager.handle_output(context, pd.DataFrame(columns=names))
    begin.assert_not_called()
    context.add_output_metadata.assert_not_called()


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"id": [1]}),
        gpd.GeoDataFrame({"id": [1]}, geometry=[Point(0, 0)], crs=4326),
    ],
)
def test_occupied_destination_stops_at_create(
    frame: pd.DataFrame, mock_ddl: MagicMock
) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    mock_ddl.side_effect = RuntimeError("table already exists")
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(RuntimeError, match="already exists"),
    ):
        manager.handle_output(context, frame)

    setup.__exit__.assert_called_once_with(None, None, None)
    mock_ddl.assert_called_once_with(ANY, conn)
    assert mock_ddl.call_args.args[0].fullname == "analytics.target"
    conn.execute.assert_not_called()
    conn.connection.driver_connection.cursor.assert_not_called()
    assert transaction.__exit__.call_args.args[0] is RuntimeError
    context.add_output_metadata.assert_not_called()


def test_date_after_null_copy_batch(mock_ddl: MagicMock) -> None:
    manager, conn, transaction, setup = _writer(batch_size=1)
    registration = date(2024, 11, 1)
    frame = pd.DataFrame({"fecha_alta": [None, registration]})
    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        manager.handle_output(_output_context(), frame)

    mock_ddl.assert_called_once()
    table = mock_ddl.call_args.args[0]
    assert str(table.c.fecha_alta.type.compile(dialect=conn.dialect)) == "DATE"
    rows = [call.args[0] for call in _copy(conn).write_row.call_args_list]
    assert rows == [(None,), (registration,)]


@pytest.mark.parametrize("size", [1, 2, 1000])
def test_bounded_copy_and_metadata(size: int, mock_ddl: MagicMock) -> None:
    manager, conn, transaction, setup = _writer(size)
    context = _output_context({"schema": 'custom " schema', "table": 'target " table'})
    frame = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4, 4],
            'quoted " column': [None, "", "a\nb", "á", "\\", "\\"],
        },
        index=pd.RangeIndex(6, name="source_index"),
    )
    original = frame.copy(deep=True)
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch(
            "cfc_dagster_utils.managers.postgres.converted_rows", wraps=converted_rows
        ) as convert,
        patch.object(pd.DataFrame, "to_sql") as to_sql,
        patch.object(gpd.GeoDataFrame, "to_postgis") as to_postgis,
    ):
        manager.handle_output(context, frame)
    mock_ddl.assert_called_once_with(ANY, conn)
    table = mock_ddl.call_args.args[0]
    ddl = str(sqlalchemy.schema.CreateTable(table).compile(dialect=conn.dialect))
    assert 'CREATE TABLE "custom "" schema"."target "" table"' in ddl
    assert '"quoted "" column" TEXT' in ddl
    assert list(table.columns.keys()) == list(frame.columns)
    assert all(column.nullable for column in table.columns)
    assert not table.primary_key.columns
    assert table.constraints == {table.primary_key}
    assert [len(call.args[0]) for call in convert.call_args_list] == [
        min(size, len(frame) - start) for start in range(0, len(frame), size)
    ]
    assert [call.args[0] for call in _copy(conn).write_row.call_args_list] == [
        (0, None),
        (1, ""),
        (2, "a\nb"),
        (3, "á"),
        (4, "\\"),
        (4, "\\"),
    ]
    cursor = (
        conn.connection.driver_connection.cursor.return_value.__enter__.return_value
    )
    cursor.copy.assert_called_once()
    assert cursor.copy.call_args.args[0].as_string() == (
        'COPY "custom "" schema"."target "" table" '
        '("id", "quoted "" column") FROM STDIN'
    )
    to_sql.assert_not_called()
    to_postgis.assert_not_called()
    pd.testing.assert_frame_equal(frame, original)
    context.add_output_metadata.assert_called_once_with(
        {
            "schema": 'custom " schema',
            "table": 'target " table',
            "relation": 'custom " schema.target " table',
            "row_count": len(frame),
        }
    )
    transaction.__exit__.assert_called_once_with(None, None, None)


@pytest.mark.parametrize("row_count", [0, 5])
def test_arrow_string_batches(row_count: int, mock_ddl: MagicMock) -> None:
    manager, conn, transaction, setup = _writer(batch_size=2)
    context = _output_context()
    expected = [
        (None, ""),
        ("", "001"),
        ("00123", "México"),
        ('a\t"b"\r\nc', r"\N"),
        (r"\.", None),
    ][:row_count]
    frame = pd.DataFrame(expected, columns=["value", "other"], dtype="string[pyarrow]")
    original = frame.copy(deep=True)

    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch("cfc_dagster_utils.managers.postgres.converted_rows") as convert,
        patch.object(
            pd.DataFrame, "to_numpy", autospec=True, side_effect=pd.DataFrame.to_numpy
        ) as to_numpy,
    ):
        manager.handle_output(context, frame)

    convert.assert_not_called()
    assert [len(call.args[0]) for call in to_numpy.call_args_list] == (
        [2, 2, 1] if row_count else []
    )
    assert [call.args[0] for call in _copy(conn).write_row.call_args_list] == expected
    assert all(
        isinstance(column.type, sqlalchemy.Text)
        for column in mock_ddl.call_args.args[0].columns
    )
    pd.testing.assert_frame_equal(frame, original)
    assert context.add_output_metadata.call_args.args[0]["row_count"] == row_count
    transaction.__exit__.assert_called_once_with(None, None, None)


@pytest.mark.parametrize("row_count", [0, 5])
def test_bulk_conversion_with_nullable_numbers(
    row_count: int, mock_ddl: MagicMock
) -> None:
    manager, conn, transaction, setup = _writer(batch_size=2)
    context = _output_context()
    frame = pd.DataFrame(
        {
            "cvegeo": pd.array(
                ["001", "", None, "004", "005"], dtype="string[pyarrow]"
            ),
            "count": pd.array([-(2**31), None, 0, 2**31 - 1, 1], dtype="Int32"),
            "average": pd.array([1.25, -0.0, None, float("inf"), 0.5], dtype="Float64"),
            "all_missing": pd.array([None] * 5, dtype="Int32"),
        }
    ).iloc[:row_count]
    original = frame.copy(deep=True)
    reference_rows = list(converted_rows(frame, frame_columns(frame)))

    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch("cfc_dagster_utils.managers.postgres.converted_rows") as convert,
        patch.object(
            pd.DataFrame, "to_numpy", autospec=True, side_effect=pd.DataFrame.to_numpy
        ) as to_numpy,
    ):
        manager.handle_output(context, frame)

    convert.assert_not_called()
    assert [len(call.args[0]) for call in to_numpy.call_args_list] == (
        [2, 2, 1] if row_count else []
    )
    written_rows = [call.args[0] for call in _copy(conn).write_row.call_args_list]
    assert written_rows == reference_rows
    assert [tuple(map(type, row)) for row in written_rows] == [
        tuple(map(type, row)) for row in reference_rows
    ]
    assert [
        column.type.compile(dialect=conn.dialect)
        for column in mock_ddl.call_args.args[0].columns
    ] == ["TEXT", "INTEGER", "DOUBLE PRECISION", "INTEGER"]
    pd.testing.assert_frame_equal(frame, original)
    assert context.add_output_metadata.call_args.args[0]["row_count"] == row_count
    transaction.__exit__.assert_called_once_with(None, None, None)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("with_date", [False, True])
def test_spatial_copy_conversion(*, streamed: bool, with_date: bool) -> None:
    manager, conn, transaction, setup = _writer(batch_size=2)
    context = _output_context()
    line = LineString([(0, 0, 0), (1, 2, 3)])
    frame = gpd.GeoDataFrame(
        {
            "path": gpd.GeoSeries([line, None, LineString(), line, line], crs=3857),
            "id": pd.array([-(2**31), None, 2**31 - 1, 1, 1], dtype="Int32"),
            "label": pd.array(
                ["001", "", None, 'México\t"\\\n', 'México\t"\\\n'],
                dtype="string[pyarrow]",
            ),
            "location": gpd.GeoSeries(
                [None, Point(), Point(1, 2), None, None], crs=4326
            ),
            "value": pd.array(
                [-0.0, float("inf"), -float("inf"), None, None], dtype="Float64"
            ),
        },
        geometry="location",
    )
    if with_date:
        frame["date"] = pd.array(
            [date(2025, 1, 1)] * len(frame), dtype="date32[pyarrow]"
        )
    original = frame.copy(deep=True)
    expected = list(converted_rows(frame, frame_columns(frame)))

    def read_frames() -> Iterator[pd.DataFrame]:
        yield frame.iloc[:3]
        yield frame.iloc[:0]
        yield frame.iloc[3:]

    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch.object(postgres, "bulk_rows", wraps=_postgres.bulk_rows) as bulk,
        patch.object(postgres, "converted_rows", wraps=converted_rows) as general,
    ):
        manager.handle_output(context, FrameBatches(read_frames) if streamed else frame)
    used, unused = (general, bulk) if with_date else (bulk, general)
    unused.assert_not_called()
    assert [len(c.args[0]) for c in used.call_args_list] == (
        [2, 1, 2] if streamed else [2, 2, 1]
    )
    cursor = (
        conn.connection.driver_connection.cursor.return_value.__enter__.return_value
    )
    cursor.copy.assert_called_once()
    rows = [c.args[0] for c in _copy(conn).write_row.call_args_list]
    assert rows == expected
    assert [tuple(map(type, row)) for row in rows] == [
        tuple(map(type, row)) for row in expected
    ]
    assert copysign(1, rows[0][4]) == -1
    assert from_wkb(rows[0][0]) == line
    assert_geodataframe_equal(frame, original)
    transaction.__exit__.assert_called_once_with(None, None, None)
    context.add_output_metadata.assert_called_once_with(
        {
            "schema": "analytics",
            "table": "target",
            "relation": "analytics.target",
            "row_count": len(expected),
            "geometry_column": "location",
        }
    )


def test_geometry_metadata_and_empty_output() -> None:
    manager, conn, transaction, setup = _writer()
    frame = gpd.GeoDataFrame(
        {"id": pd.Series(dtype="Int64")}, geometry=gpd.GeoSeries([], crs=4326)
    )
    frame.rename_geometry("geom", inplace=True)
    context = _output_context()

    def check_commit(_metadata: object) -> None:
        transaction.__exit__.assert_called_once_with(None, None, None)

    context.add_output_metadata.side_effect = check_commit
    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        manager.handle_output(context, frame)
    _copy(conn).write_row.assert_not_called()
    context.add_output_metadata.assert_called_once_with(
        {
            "schema": "analytics",
            "table": "target",
            "relation": "analytics.target",
            "row_count": 0,
            "geometry_column": "geom",
        }
    )


def test_geometry_column_requires_string_name() -> None:
    manager, _, _, _ = _writer()
    frame = gpd.GeoDataFrame({0: [Point(0, 0)]}, geometry=0, crs=4326)
    with (
        patch.object(PostgresResource, "begin") as begin,
        pytest.raises(TypeError, match="geometry column"),
    ):
        manager.handle_output(_output_context(), frame)
    begin.assert_not_called()


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"id": [1, 2]}),
        pd.DataFrame({"id": ["1", "2"]}, dtype="string[pyarrow]"),
        pd.DataFrame(
            {
                "id": pd.array(["001", "002"], dtype="string[pyarrow]"),
                "count": pd.array([1, None], dtype="Int32"),
                "average": pd.array([1.25, 0.5], dtype="Float64"),
            }
        ),
    ],
)
def test_failure_rolls_back_without_success_metadata(
    frame: pd.DataFrame, mock_ddl: MagicMock
) -> None:
    manager, conn, transaction, setup = _writer(1)
    context = _output_context()
    _copy(conn).write_row.side_effect = [None, RuntimeError("write failed")]
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(RuntimeError, match="write failed"),
    ):
        manager.handle_output(context, frame)
    setup.__exit__.assert_called_once_with(None, None, None)
    mock_ddl.assert_called_once_with(ANY, conn)
    assert transaction.__exit__.call_args.args[0] is RuntimeError
    context.add_output_metadata.assert_not_called()


def test_commit_failure_has_no_success_metadata() -> None:
    manager, _, transaction, setup = _writer()
    context = _output_context()
    transaction.__exit__.side_effect = RuntimeError("commit failed")
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(RuntimeError, match="commit failed"),
    ):
        manager.handle_output(context, pd.DataFrame({"id": [1]}))
    context.add_output_metadata.assert_not_called()


@pytest.mark.parametrize("value", [None, True, False, 0, -1, 1.5, "1000"])
def test_batch_size_is_strictly_positive_integer(value: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        PostgresIOManager.model_validate(
            {"postgres_resource": _resource(), "batch_size": value}
        )


def test_rejects_unknown_outputs_and_inputs() -> None:
    manager, _, _, _ = _writer()
    with (
        patch.object(PostgresResource, "begin") as begin,
        pytest.raises(TypeError, match="Unsupported"),
    ):
        manager.handle_output(_output_context(), MagicMock(spec=dict))
    begin.assert_not_called()
    with pytest.raises(NotImplementedError, match="output-only"):
        manager.load_input(MagicMock(spec=dg.InputContext))


@pytest.mark.parametrize("failure", ["lock", "create", "commit"])
def test_schema_setup_failure_prevents_table_write(
    failure: str, mock_ddl: MagicMock
) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    reader = _reader([pd.DataFrame({"id": [1]})])
    error = RuntimeError("setup failed")
    setup_conn = setup.__enter__.return_value
    if failure == "commit":
        setup.__exit__.side_effect = error
    else:
        setup_conn.execute.side_effect = [error] if failure == "lock" else [None, error]
    with (
        patch.object(
            PostgresResource, "begin", side_effect=[setup, transaction]
        ) as begin,
        pytest.raises(RuntimeError, match="setup failed"),
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    reader.close.assert_called_once_with()
    assert begin.call_count == 1
    mock_ddl.assert_not_called()
    transaction.__enter__.assert_not_called()
    conn.connection.driver_connection.cursor.assert_not_called()
    context.add_output_metadata.assert_not_called()


def test_schema_setup_commits_before_table_write() -> None:
    manager, conn, transaction, setup = _writer()
    setup_conn = setup.__enter__.return_value

    def enter_write() -> MagicMock:
        setup.__exit__.assert_called_once_with(None, None, None)
        return conn

    transaction.__enter__.side_effect = enter_write
    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        manager.handle_output(
            _output_context({"schema": 'custom " schema', "table": "target"}),
            pd.DataFrame({"id": [1]}),
        )
    lock, create = setup_conn.execute.call_args_list
    assert str(lock.args[0]) == "SELECT pg_advisory_xact_lock(:lock_id)"
    assert lock.args[1] == {"lock_id": 2621279102301430195}
    assert str(create.args[0]) == 'CREATE SCHEMA IF NOT EXISTS "custom "" schema"'
    conn.execute.assert_not_called()


def test_schema_name_with_bind_marker_and_percent_is_quoted_once() -> None:
    manager, _, transaction, setup = _writer()
    setup_conn = setup.__enter__.return_value
    context = _output_context({"schema": 'odd " :field %', "table": "target"})
    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        manager.handle_output(context, pd.DataFrame({"id": [1]}))

    _, create = setup_conn.execute.call_args_list
    compiled = create.args[0].compile(dialect=setup_conn.dialect)
    assert not compiled.params
    assert str(compiled) == 'CREATE SCHEMA IF NOT EXISTS "odd "" :field %%"'


@pytest.fixture(scope="module")
def dagster_instance() -> Iterator[dg.DagsterInstance]:
    # Initialize Dagster storage before mocking table creation for PostgreSQL.
    with dg.DagsterInstance.ephemeral() as instance:
        yield instance


@pytest.mark.parametrize("mode", ["frame", "stream"])
def test_dagster_materializes_one_output(
    mode: str, dagster_instance: dg.DagsterInstance
) -> None:
    manager, conn, transaction, setup = _writer()
    metadata = {"schema": "analytics", "table": "target"}
    frame = pd.DataFrame({"id": [3, 4]})
    factory = MagicMock(side_effect=lambda: (frame.iloc[[i]] for i in range(2)))

    @dg.asset(io_manager_key="postgres", metadata=metadata)
    def streamed() -> FrameBatches:
        output = FrameBatches(factory)
        factory.assert_not_called()
        return output

    @dg.asset(io_manager_key="postgres", metadata=metadata)
    def complete() -> pd.DataFrame:
        return frame

    asset = streamed if mode == "stream" else complete
    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        result = dg.materialize(
            [asset], resources={"postgres": manager}, instance=dagster_instance
        )
    assert result.success
    assert len(result.get_asset_materialization_events()) == 1
    assert factory.call_count == (1 if mode == "stream" else 0)
    assert [c.args[0] for c in _copy(conn).write_row.call_args_list] == [(3,), (4,)]


def _reader(values: Iterable[object]) -> MagicMock:
    reader = MagicMock()
    reader.__iter__.side_effect = [reader]  # A second pass fails immediately.
    reader.__next__.side_effect = values
    return reader


def test_stream_one_pass_and_bounded_conversion(mock_ddl: MagicMock) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    cursor = (
        conn.connection.driver_connection.cursor.return_value.__enter__.return_value
    )
    sink = _copy(conn)
    first_size = 2500
    expected = [*range(first_size), *range(501)]

    def read_frames() -> Iterator[pd.DataFrame]:
        setup.__enter__.assert_not_called()
        yield pd.DataFrame({"id": range(first_size)})
        assert sink.write_row.call_count == first_size
        yield pd.DataFrame({"id": pd.Series(dtype="int64")})
        assert sink.write_row.call_count == first_size
        yield pd.DataFrame({"id": range(501)})
        assert sink.write_row.call_count == len(expected)

    reader = _reader(read_frames())
    reader.close.side_effect = cursor.copy.return_value.__exit__.assert_not_called
    transaction.__exit__.side_effect = lambda *_: (
        cursor.copy.return_value.__exit__.assert_called_once_with(None, None, None)
    )
    factory = MagicMock(side_effect=[reader])
    context.add_output_metadata.side_effect = lambda _: (
        transaction.__exit__.assert_called_once_with(None, None, None)
    )
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch(
            "cfc_dagster_utils.managers.postgres.converted_rows", wraps=converted_rows
        ) as convert,
    ):
        manager.handle_output(context, FrameBatches(factory))

    factory.assert_called_once_with()
    mock_ddl.assert_called_once_with(ANY, conn)
    cursor.copy.assert_called_once()
    reader.close.assert_called_once_with()
    cursor.copy.return_value.__exit__.assert_called_once_with(None, None, None)
    assert [len(c.args[0]) for c in convert.call_args_list] == [1000, 1000, 500, 501]
    assert [c.args[0] for c in sink.write_row.call_args_list] == [
        (i,) for i in expected
    ]
    context.add_output_metadata.assert_called_once_with(
        {
            "schema": "analytics",
            "table": "target",
            "relation": "analytics.target",
            "row_count": len(expected),
        }
    )


@pytest.mark.parametrize(
    ("initial", "later"),
    [([], []), ([], [23]), ([None, None], [23])],
)
def test_stream_compatible_storage(
    initial: list[None], later: list[int], mock_ddl: MagicMock
) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()

    def read_frames() -> Iterator[pd.DataFrame]:
        yield pd.DataFrame({"value": pd.Series(initial, dtype="Int32")})
        yield pd.DataFrame({"value": pd.Series(later, dtype="int32")})

    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch(
            "cfc_dagster_utils.managers.postgres.converted_rows", wraps=converted_rows
        ) as convert,
    ):
        manager.handle_output(context, FrameBatches(read_frames))
    assert convert.call_count == bool(later)
    assert str(mock_ddl.call_args.args[0].c.value.type) == "INTEGER"
    assert [c.args[0] for c in _copy(conn).write_row.call_args_list] == [
        (v,) for v in initial + later
    ]
    assert context.add_output_metadata.call_args.args[0]["row_count"] == len(
        initial + later
    )


def test_stream_requires_valid_metadata_before_opening() -> None:
    manager, _, _, _ = _writer()
    factory = MagicMock()
    with (
        patch.object(PostgresResource, "begin") as begin,
        pytest.raises(ValueError, match="metadata"),
    ):
        manager.handle_output(_output_context({}), FrameBatches(factory))
    factory.assert_not_called()
    begin.assert_not_called()


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ([], "Unsupported"),
        ((i for i in ()), "Unsupported"),
        (FrameBatches(NonCallableMagicMock()), "callable"),
        (FrameBatches(MagicMock(return_value=[])), "iterator"),
        (FrameBatches(MagicMock(return_value=iter([]))), "close"),
    ],
)
def test_invalid_stream_contract(output: MagicMock, message: str) -> None:
    manager, _, _, _ = _writer()
    with (
        patch.object(PostgresResource, "begin") as begin,
        pytest.raises(TypeError, match=message),
    ):
        manager.handle_output(_output_context(), output)
    begin.assert_not_called()


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ([], ValueError, "typed zero-row frame"),
        ([OSError("first read failed")], OSError, "first read"),
        ([None], TypeError, "DataFrame"),
        ([pd.DataFrame()], ValueError, "column"),
        ([pd.DataFrame(columns=["id", "id"])], ValueError, "column"),
    ],
)
def test_invalid_first_batch_closes_before_connecting(
    values: list[object],
    error: type[Exception],
    message: str,
) -> None:
    manager, _, _, _ = _writer()
    context = _output_context()
    reader = _reader(values)
    with (
        patch.object(PostgresResource, "begin") as begin,
        pytest.raises(error, match=message),
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    reader.close.assert_called_once_with()
    begin.assert_not_called()
    context.add_output_metadata.assert_not_called()


def test_stream_collision_closes_reader_without_second_read(
    mock_ddl: MagicMock,
) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    reader = _reader([pd.DataFrame({"id": [1]})])
    factory = MagicMock(return_value=reader)
    mock_ddl.side_effect = RuntimeError("table already exists")

    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(RuntimeError, match="already exists"),
    ):
        manager.handle_output(context, FrameBatches(factory))

    factory.assert_called_once_with()
    reader.__next__.assert_called_once_with()
    reader.close.assert_called_once_with()
    conn.connection.driver_connection.cursor.assert_not_called()
    assert transaction.__exit__.call_args.args[0] is RuntimeError
    context.add_output_metadata.assert_not_called()


@pytest.mark.parametrize("failure", ["cursor", "copy", "entry"])
def test_copy_entry_failure_closes_producer(failure: str) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    reader = _reader([pd.DataFrame({"id": [1]})])
    cursor = conn.connection.driver_connection.cursor
    copy = cursor.return_value.__enter__.return_value.copy
    error = RuntimeError("open failed")
    {"cursor": cursor, "copy": copy, "entry": copy.return_value.__enter__}[
        failure
    ].side_effect = error
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(RuntimeError, match="open failed"),
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))

    assert (
        "Opening cursor" if failure == "cursor" else "Opening COPY"
    ) in error.__notes__
    reader.__next__.assert_called_once_with()
    reader.close.assert_called_once_with()
    copy.return_value.__exit__.assert_not_called()
    if failure != "cursor":
        cursor.return_value.__exit__.assert_called_once_with(RuntimeError, error, ANY)
    transaction.__exit__.assert_called_once_with(RuntimeError, error, ANY)
    context.add_output_metadata.assert_not_called()


@pytest.mark.parametrize("completed", [1, 2])
def test_reader_failure_between_yields_or_after_final_batch(completed: int) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    error = OSError("read failed")
    frame = pd.DataFrame({"id": [1]})

    def read() -> Iterator[pd.DataFrame]:
        yield frame
        if completed == 1:
            raise error
        yield frame.iloc[:0]
        raise error

    reader = _reader(read())
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(OSError, match="read failed") as caught,
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    assert caught.value is error
    assert caught.traceback[-1].name == "read"
    assert f"Reading producer after {completed} completed batches" in error.__notes__
    assert "analytics.target" in " ".join(error.__notes__)
    _copy(conn).write_row.assert_called_once_with((1,))
    reader.close.assert_called_once_with()
    transaction.__exit__.assert_called_once_with(OSError, error, ANY)
    context.add_output_metadata.assert_not_called()


@pytest.mark.parametrize("with_date", [False, True])
def test_stream_geometry_encoding_failure(*, with_date: bool) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    frame = gpd.GeoDataFrame(geometry=[Point(1, 2)], crs=4326)
    if with_date:
        frame["date"] = pd.array([date(2025, 1, 1)], dtype="date32[pyarrow]")
    reader = _reader([frame, frame.iloc[:0], frame])
    expected = list(converted_rows(frame, frame_columns(frame)))
    error = ValueError("private")
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch.object(_postgres, "to_wkb", side_effect=[[expected[0][0]], error]),
        pytest.raises(ValueError, match="private") as caught,
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    assert caught.value is error
    assert "Column 'geometry'" in error.__notes__
    assert "Converting rows" in error.__notes__
    assert "Processing batch 3" in error.__notes__
    assert "PostgreSQL destination analytics.target" in error.__notes__
    assert "private" not in " ".join(error.__notes__)
    _copy(conn).write_row.assert_called_once_with(expected[0])
    reader.close.assert_called_once_with()
    transaction.__exit__.assert_called_once_with(ValueError, error, ANY)
    context.add_output_metadata.assert_not_called()


def test_stream_geometry_switches_to_general_for_object_values() -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    frame = gpd.GeoDataFrame(
        {"label": pd.array(["001"], dtype="string[pyarrow]")},
        geometry=[Point(1, 2)],
        crs=4326,
    )
    later = frame.copy()
    later["label"] = pd.Series([["private"]], dtype=object)
    reader = _reader([frame, later])
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch.object(postgres, "converted_rows", wraps=converted_rows) as general,
        pytest.raises(TypeError, match="unsupported value type list") as caught,
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    general.assert_called_once()
    assert "Column 'label'" in caught.value.__notes__
    assert "Processing batch 2" in caught.value.__notes__
    assert "private" not in " ".join(caught.value.__notes__)
    _copy(conn).write_row.assert_called_once_with(
        next(converted_rows(frame, frame_columns(frame)))
    )
    reader.close.assert_called_once_with()
    transaction.__exit__.assert_called_once_with(TypeError, caught.value, ANY)
    context.add_output_metadata.assert_not_called()


def test_conversion_failure_in_second_slice_identifies_batch_and_column() -> None:
    manager, conn, transaction, setup = _writer(batch_size=1)
    context = _output_context()
    frame = pd.DataFrame({"reading": ["first", "second", "private"]}, dtype=object)
    reader = _reader([frame.iloc[:1], frame.iloc[:0], frame.iloc[1:]])
    error = ValueError("private")
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch.object(
            _postgres, "convert_value", side_effect=["first", "second", error]
        ),
        pytest.raises(ValueError, match="private") as caught,
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    assert caught.value is error
    notes = " ".join(error.__notes__)
    assert "analytics.target" in notes
    assert "Converting" in notes
    assert "batch 3" in notes
    assert "reading" in notes
    assert "private" not in notes
    assert [c.args[0] for c in _copy(conn).write_row.call_args_list] == [
        ("first",),
        ("second",),
    ]
    reader.close.assert_called_once_with()
    transaction.__exit__.assert_called_once_with(ValueError, error, ANY)
    context.add_output_metadata.assert_not_called()


@pytest.mark.parametrize("failure", ["write", "close", "both", "finish"])
def test_load_failure_unwinds_copy_cursor_and_transaction(failure: str) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    reader = _reader([pd.DataFrame({"id": [1]})])
    cursor = conn.connection.driver_connection.cursor.return_value
    copy = cursor.__enter__.return_value.copy.return_value
    primary = RuntimeError("primary")

    def fail_write(_row: object) -> None:
        raise primary

    if failure in {"write", "both"}:
        _copy(conn).write_row.side_effect = fail_write
    if failure == "both":
        reader.close.side_effect = OSError("private")
        copy.__exit__.side_effect = ValueError("private")
    elif failure == "close":
        reader.close.side_effect = primary
    elif failure == "finish":
        copy.__exit__.side_effect = primary
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(RuntimeError, match="primary") as caught,
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    assert caught.value is primary
    notes = " ".join(primary.__notes__)
    if failure == "both":
        assert caught.traceback[-1].name == "fail_write"
        assert "Writing COPY row" in notes
        assert "Cleanup of producer also failed (OSError)" in notes
        assert "Cleanup of COPY also failed (ValueError)" in notes
        assert "private" not in notes
    reader.close.assert_called_once_with()
    if failure == "finish":
        copy.__exit__.assert_called_once_with(None, None, None)
    else:
        copy.__exit__.assert_called_once_with(RuntimeError, primary, ANY)
    cursor.__exit__.assert_called_once_with(RuntimeError, primary, ANY)
    transaction.__exit__.assert_called_once_with(RuntimeError, primary, ANY)
    context.add_output_metadata.assert_not_called()


@pytest.mark.parametrize("failure", ["rollback", "uncertain", "metadata"])
def test_only_a_new_invocation_restarts_the_stream(
    failure: str, mock_ddl: MagicMock
) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    frames = [pd.DataFrame({"id": [i]}) for i in (1, 2)]
    first, retry = _reader(frames), _reader(frames)
    factory = MagicMock(side_effect=[first, retry])
    output = FrameBatches(factory)
    error = ConnectionError("lost connection")
    if failure == "rollback":
        _copy(conn).write_row.side_effect = [None, error]
    elif failure == "uncertain":
        transaction.__exit__.side_effect = error
    else:
        context.add_output_metadata.side_effect = error

    transactions = [setup, transaction]
    with (
        patch.object(PostgresResource, "begin", side_effect=transactions) as begin,
        pytest.raises(ConnectionError, match="lost connection"),
    ):
        manager.handle_output(context, output)
    factory.assert_called_once_with()
    first.close.assert_called_once_with()
    mock_ddl.assert_called_once()
    assert begin.call_count == len(transactions)
    if failure == "metadata":
        transaction.__exit__.assert_called_once_with(None, None, None)
        context.add_output_metadata.assert_called_once()
        assert "after commit" in " ".join(error.__notes__)
    else:
        context.add_output_metadata.assert_not_called()
    if failure == "uncertain":
        assert "Committing table load" in error.__notes__
        return

    _, conn, transaction, setup = _writer()
    context = _output_context()
    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        if failure == "rollback":
            manager.handle_output(context, output)
            assert [c.args[0] for c in _copy(conn).write_row.call_args_list] == [
                (1,),
                (2,),
            ]
            context.add_output_metadata.assert_called_once()
        else:
            mock_ddl.side_effect = RuntimeError("already exists")
            with pytest.raises(RuntimeError, match="already exists"):
                manager.handle_output(context, output)
            retry.__next__.assert_called_once_with()
            conn.connection.driver_connection.cursor.assert_not_called()
            context.add_output_metadata.assert_not_called()
    retry.close.assert_called_once_with()


_DATES = pd.DataFrame({"x": [date(2026, 1, 1), None]}, dtype=object)
_ALL_NULL = pd.DataFrame({"x": [None]}, dtype=object)
_EMPTY_OBJECT = pd.DataFrame({"x": []}, dtype=object)


@pytest.mark.parametrize(
    ("first", "later"),
    [
        (pd.DataFrame({"x": [1]}), None),
        (pd.DataFrame({"x": [1], "y": [2]}), pd.DataFrame({"y": [1], "x": [2]})),
        (pd.DataFrame({"x": [1]}), pd.DataFrame({"x": [1], "y": [2]})),
        (pd.DataFrame({"x": [1], "y": [2]}), pd.DataFrame({"x": [1]})),
        (
            pd.DataFrame({"x": [1]}, dtype="Int32"),
            pd.DataFrame({"x": [1]}, dtype="Int64"),
        ),
        (pd.DataFrame({"x": [pd.Timedelta(123)]}), pd.DataFrame({"x": [123]})),
        (
            pd.DataFrame({"x": [pd.Timestamp(0, tz="UTC")]}),
            pd.DataFrame({"x": [pd.Timestamp(0, tz="Asia/Tokyo")]}),
        ),
        (
            pd.DataFrame({"x": [pd.Timestamp(0, tz="UTC")]}),
            pd.DataFrame({"x": [pd.Timestamp(0)]}),
        ),
        (
            pd.DataFrame(
                {"x": [pd.Timestamp(0, tz=timezone(timedelta(hours=-6), "CST"))]}
            ),
            pd.DataFrame(
                {"x": [pd.Timestamp(0, tz=timezone(timedelta(hours=8), "CST"))]}
            ),
        ),
        (
            pd.DataFrame({"x": [pd.Timestamp("2024-01-01", tz="America/New_York")]}),
            pd.DataFrame({"x": [pd.Timestamp("2024-01-01", tz="America/Panama")]}),
        ),
        (_DATES, _ALL_NULL),
        (_ALL_NULL, _DATES),
        (_DATES, _EMPTY_OBJECT),
        (_EMPTY_OBJECT, _DATES),
    ],
)
def test_stream_rejects_incompatible_batch_before_writing(
    first: pd.DataFrame,
    later: pd.DataFrame | None,
) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    reader = _reader([first, later])
    error = TypeError if later is None else ValueError
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(error, match=r"DataFrame|[Cc]olumn") as caught,
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))

    notes = " ".join(caught.value.__notes__)
    assert "Validating batch 2" in notes
    if later is not None:
        assert "'x'" in notes or "'y'" in notes
    assert _copy(conn).write_row.call_count == len(first)
    reader.close.assert_called_once_with()
    assert transaction.__exit__.call_args.args[0] is error
    context.add_output_metadata.assert_not_called()


def test_stream_temporal_precision() -> None:
    manager, conn, transaction, setup = _writer()
    frame = pd.DataFrame(
        {"time": [pd.Timestamp(1999, tz=UTC)], "delta": [pd.Timedelta(123)]}
    )

    def read_frames() -> Iterator[pd.DataFrame]:
        yield frame.iloc[:0]
        yield frame

    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        manager.handle_output(_output_context(), FrameBatches(read_frames))
    _copy(conn).write_row.assert_called_once_with(
        (datetime(1970, 1, 1, microsecond=1, tzinfo=UTC), 123)
    )


@pytest.mark.parametrize(
    ("native_zone", "arrow_zone"),
    [
        (timezone(timedelta(hours=-6)), "-06:00"),
        ("America/New_York", "America/New_York"),
    ],
)
def test_stream_native_and_arrow_timezones(
    native_zone: timezone | str, arrow_zone: str
) -> None:
    arrow = pytest.importorskip("pyarrow")
    manager, conn, transaction, setup = _writer()
    winter = pd.Timestamp("2024-01-01", tz=native_zone)
    summer = pd.Timestamp("2024-07-01", tz=native_zone)
    dtype = pd.ArrowDtype(arrow.timestamp("us", tz=arrow_zone))

    def read_frames() -> Iterator[pd.DataFrame]:
        yield pd.DataFrame({"ts": [winter]})
        yield pd.DataFrame({"ts": pd.Series([summer], dtype=dtype)})

    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        manager.handle_output(_output_context(), FrameBatches(read_frames))
    assert [c.args[0] for c in _copy(conn).write_row.call_args_list] == [
        (winter,),
        (summer,),
    ]


def test_stream_nullable_arrow_dates(mock_ddl: MagicMock) -> None:
    arrow = pytest.importorskip("pyarrow")
    manager, conn, transaction, setup = _writer()
    value = date(2026, 1, 1)

    def read_frames() -> Iterator[pd.DataFrame]:
        for values in ([], [None], [value]):
            yield pd.DataFrame(
                {"day": pd.Series(values, dtype=pd.ArrowDtype(arrow.date32()))}
            )

    with patch.object(PostgresResource, "begin", side_effect=[setup, transaction]):
        manager.handle_output(_output_context(), FrameBatches(read_frames))
    assert str(mock_ddl.call_args.args[0].c.day.type) == "DATE"
    assert [c.args[0] for c in _copy(conn).write_row.call_args_list] == [
        (None,),
        (value,),
    ]


@pytest.mark.parametrize("empty", [False, True])
def test_stream_spatial_schema_from_empty_frame(
    mock_ddl: MagicMock, *, empty: bool
) -> None:
    manager, conn, transaction, setup = _writer(batch_size=1)
    context = _output_context()
    ring = LinearRing([(0, 0), (3, 0), (0, 1), (0, 0)])
    points = [Point(1, 2, 3), Point(), None, Point(5, 6)]
    areas = [ring, None, Polygon(), Polygon(ring)]
    geographic, projected = 4326, 102003
    frame = gpd.GeoDataFrame(
        {
            "point": gpd.GeoSeries(points, crs=geographic),
            "id": pd.array(range(len(points)), dtype="Int32"),
            "area": gpd.GeoSeries(areas, crs=f"ESRI:{projected}"),
        },
        geometry="area",
    )
    frames = [frame.iloc[:0]]
    if not empty:
        later = frame.iloc[2:].copy()
        later["point"] = later["point"].set_crs("urn:ogc:def:crs:EPSG::4326")
        frames.extend([frame.iloc[:2], later])
    originals = [batch.copy(deep=True) for batch in frames]
    context.add_output_metadata.side_effect = lambda _: (
        transaction.__exit__.assert_called_once_with(None, None, None)
    )
    with (
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        patch.object(_postgres, "geometry_srid", wraps=_postgres.geometry_srid) as srid,
    ):
        manager.handle_output(context, FrameBatches(lambda: (f for f in frames)))

    assert [call.args[0].name for call in srid.call_args_list] == ["point", "area"]
    assert list(mock_ddl.call_args.args[0].columns.keys()) == ["point", "id", "area"]
    cursor = (
        conn.connection.driver_connection.cursor.return_value.__enter__.return_value
    )
    assert cursor.copy.call_args.args[0].as_string() == (
        'COPY "analytics"."target" ("point", "id", "area") FROM STDIN'
    )
    rows = [call.args[0] for call in _copy(conn).write_row.call_args_list]
    assert len(rows) == (0 if empty else len(frame))
    for index, (point, identifier, area) in enumerate(rows):
        assert identifier == index
        for encoded, expected, code in (
            (point, points[index], geographic),
            (area, LineString(ring) if index == 0 else areas[index], projected),
        ):
            if expected is None:
                assert encoded is None
            else:
                decoded = from_wkb(encoded)
                assert decoded == expected
                assert decoded.has_z == expected.has_z
                assert get_srid(decoded) == code
    context.add_output_metadata.assert_called_once_with(
        {
            "schema": "analytics",
            "table": "target",
            "relation": "analytics.target",
            "row_count": len(rows),
            "geometry_column": "area",
        }
    )
    for batch, original in zip(frames, originals, strict=True):
        assert_geodataframe_equal(batch, original)


_WGS84 = 4326
_CUSTOM_CRS = "+proj=aeqd +lat_0=12.34 +lon_0=56.78 +datum=WGS84"


def test_stream_warns_once_per_unresolved_geometry_per_attempt() -> None:
    manager, conn, transaction, setup = _writer()
    frame = gpd.GeoDataFrame(
        {
            "missing": gpd.GeoSeries([Point(1, 2)]),
            "custom": gpd.GeoSeries([Point(3, 4)], crs=_CUSTOM_CRS),
        },
        geometry="custom",
    )

    def read_frames() -> Iterator[pd.DataFrame]:
        yield frame.iloc[:0]
        yield frame
        yield frame

    output = FrameBatches(read_frames)
    for _ in range(2):
        with (
            patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
            pytest.warns(UserWarning, match="SRID 0") as caught,
        ):
            manager.handle_output(_output_context(), output)
        assert len(caught) == len(frame.columns)
        for warning, name in zip(caught, frame.columns, strict=True):
            assert f"Column {name!r}" in str(warning.message)
    for call in _copy(conn).write_row.call_args_list:
        assert [get_srid(from_wkb(value)) for value in call.args[0]] == [0, 0]


def _spatial_batch(crs: str | int | None = _WGS84) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "source": gpd.GeoSeries([Point(1, 2)], crs=crs),
            "id": pd.array([1], dtype="Int32"),
            "target": gpd.GeoSeries([Point(3, 4)], crs=3857),
        },
        geometry="target",
    )


@pytest.mark.parametrize(
    ("first", "later", "message"),
    [
        (_spatial_batch(None), _spatial_batch(), "source.*CRS"),
        (_spatial_batch(), _spatial_batch(None), "source.*CRS"),
        (_spatial_batch(), _spatial_batch(3857), "source.*CRS"),
        (_spatial_batch(), _spatial_batch("OGC:CRS84"), "source.*CRS"),
        (
            _spatial_batch(_CUSTOM_CRS),
            _spatial_batch(_CUSTOM_CRS.replace("12.34", "13.45")),
            "source.*CRS",
        ),
        (_spatial_batch(), _spatial_batch().set_geometry("source"), "active geometry"),
        (_spatial_batch(), _spatial_batch().astype({"id": "Int64"}), "id.*type"),
        (_spatial_batch(), _spatial_batch().assign(source=["value"]), "source.*type"),
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_stream_spatial_drift_aborts_before_writing_batch(
    first: gpd.GeoDataFrame,
    later: gpd.GeoDataFrame,
    message: str,
    *,
    empty: bool,
) -> None:
    manager, conn, transaction, setup = _writer()
    context = _output_context()
    reader = _reader([first.iloc[:0], first, later.iloc[:0] if empty else later])
    expected_warning = (
        pytest.warns(UserWarning, match="source.*SRID 0")
        if first["source"].crs != _WGS84
        else nullcontext()
    )
    with (
        expected_warning,
        patch.object(PostgresResource, "begin", side_effect=[setup, transaction]),
        pytest.raises(ValueError, match=f"(?i){message}"),
    ):
        manager.handle_output(context, FrameBatches(lambda: reader))
    _copy(conn).write_row.assert_called_once()
    reader.close.assert_called_once_with()
    assert transaction.__exit__.call_args.args[0] is ValueError
    context.add_output_metadata.assert_not_called()
