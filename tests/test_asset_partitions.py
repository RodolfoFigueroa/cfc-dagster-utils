from pathlib import Path
from unittest.mock import Mock

import dagster as dg
import pandas as pd
import pytest

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.json import JSONSerializer
from cfc_dagster_utils.serializers.parquet import ParquetSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

_STATES = dg.StaticPartitionsDefinition(["01", "02", "03"])
_STRING = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, str),
    name="PartitionString",
    typing_type=str,
)
_EMPTY = dg.PartitionKeyRange("02", "01")
_ONE = dg.PartitionKeyRange("02", "02")
_MANY = dg.PartitionKeyRange("01", "02")
_MULTI = dg.MultiPartitionsDefinition(
    {
        "year": dg.StaticPartitionsDefinition(["2020"]),
        "state": _STATES,
    }
)


def _json_manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=JSONSerializer(),
    )


def test_independent_templates_access_only_selected_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    raw = dg.AssetSpec(
        "raw_population",
        partitions_def=_STATES,
        metadata={"relative_path": "2020/ITER_{partition_key}CSV20.csv"},
    )

    @dg.asset(
        partitions_def=_STATES,
        ins={"csv": dg.AssetIn(key=raw.key, input_manager_key="source_file")},
        io_manager_key="parquet",
        metadata={"relative_path": "population/state_{partition_key}.parquet"},
    )
    def population(csv: Path) -> pd.DataFrame:
        return pd.read_csv(csv, dtype={"state": "string"})

    original = tmp_path / "2020/ITER_02CSV20.csv"
    original.parent.mkdir()
    original.write_text("state,count\n02,12\n")
    destination = tmp_path / "population/state_02.parquet"
    destination.parent.mkdir()
    other = destination.with_name("state_01.parquet")
    other.write_bytes(b"unchanged")
    seen = []
    resolve = LocalFileStorageResource.resolve_path

    def record(resource: LocalFileStorageResource, location: str) -> Path:
        seen.append(location)
        return resolve(resource, location)

    monkeypatch.setattr(LocalFileStorageResource, "resolve_path", record)
    result = dg.materialize(
        [raw, population],
        resources={
            "source_file": FileIOManager(file_storage_resource=storage),
            "parquet": FileIOManager(
                file_storage_resource=storage, serializer=ParquetSerializer()
            ),
        },
        partition_key="02",
        selection=[population],
    )
    assert result.success
    assert seen == ["2020/ITER_02CSV20.csv"]
    assert pd.read_parquet(destination).to_dict("records") == [
        {"state": "02", "count": 12}
    ]
    assert other.read_bytes() == b"unchanged"
    assert set(destination.parent.iterdir()) == {other, destination}


@pytest.mark.parametrize(
    ("key", "definition", "template", "relative"),
    [
        ("01.1.01", None, None, "population/01.1.01.parquet"),
        (
            "01|2020",
            dg.StaticPartitionsDefinition(["01|2020"]),
            None,
            "population/01|2020.parquet",
        ),
        ("01|2020", _MULTI, None, "population/01/2020.parquet"),
        ("01|2020", _MULTI, "all/{partition_key}.data", "all/01|2020.data"),
    ],
)
def test_partition_locations(
    tmp_path: Path,
    key: str,
    definition: dg.PartitionsDefinition | None,
    template: str | None,
    relative: str,
) -> None:
    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=ParquetSerializer(),
    )
    frame = pd.DataFrame({"count": [12]})
    with dg.build_output_context(
        asset_key="population",
        asset_partitions_def=definition,
        partition_key=key,
        definition_metadata={"relative_path": template} if template else {},
    ) as context:
        manager.handle_output(context, frame)
        assert context.get_logged_metadata()["relative_path"] == dg.MetadataValue.text(
            relative
        )
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / relative), frame)


def test_real_dagster_dictionary_of_paths_skips_decoding(tmp_path: Path) -> None:
    source = dg.AssetSpec("population", partitions_def=_STATES)
    locations = {key: tmp_path / f"population/{key}.json" for key in ("01", "02", "03")}
    (tmp_path / "population").mkdir()
    for path in locations.values():
        path.write_text("undecodable")

    @dg.asset(
        ins={
            "population": dg.AssetIn(
                input_manager_key="files", metadata={"load_by_partition": True}
            )
        }
    )
    def reader(population: dict[str, Path]) -> list[str]:
        assert population == locations
        return sorted(population)

    result = dg.materialize(
        [source, reader],
        resources={"files": _json_manager(tmp_path), "io_manager": dg.mem_io_manager},
        selection=[reader],
    )
    assert result.output_for_node("reader") == ["01", "02", "03"]


@pytest.mark.parametrize("selection", [_EMPTY, _ONE, _MANY])
@pytest.mark.parametrize("as_path", [True, False])
def test_single_value_and_partition_mapping(
    tmp_path: Path, selection: dg.PartitionKeyRange, *, as_path: bool
) -> None:
    manager = _json_manager(tmp_path)
    (tmp_path / "population").mkdir()
    expected = {}
    for key in ("01", "02"):
        path = tmp_path / f"population/{key}.json"
        value = {"state": key}
        JSONSerializer().write(value, path)
        if selection == _MANY or (selection == _ONE and key == "02"):
            expected[key] = path if as_path else value

    def load(*, by_partition: bool) -> object:
        annotation = Path if as_path else dict[str, str]
        with (
            dg.build_output_context(
                asset_key="population", definition_metadata={"load_by_partition": True}
            ) as upstream,
            dg.build_input_context(
                asset_key="population",
                upstream_output=upstream,
                asset_partitions_def=_STATES,
                asset_partition_key_range=selection,
                definition_metadata={"load_by_partition": True} if by_partition else {},
                dagster_type=dg.DagsterType(
                    type_check_fn=lambda _context, _value: True,
                    name="PartitionValue",
                    typing_type=dict[str, annotation] if by_partition else annotation,
                ),
            ) as context,
        ):
            return manager.load_input(context)

    if selection == _ONE:
        assert load(by_partition=False) == expected["02"]
    else:
        with pytest.raises(ValueError, match="exactly one asset partition"):
            load(by_partition=False)
    assert load(by_partition=True) == expected


@pytest.mark.parametrize(
    ("key", "template"),
    [
        ("02", "/absolute/{partition_key}"),
        ("02", "../{partition_key}"),
        ("02", "{partition_key}/{other}"),
        ("02", "{partition_key:03}"),
        (None, "population/{partition_key}"),
        ("a/b", None),
        (r"a\b", None),
        ("..", None),
        ("a/b", "file_{partition_key}"),
        (r"a\b", "file_{partition_key}"),
        ("..", "file_{partition_key}"),
        ("C", "{partition_key}:unsafe"),
    ],
)
def test_invalid_locations_rejected_before_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str | None,
    template: str | None,
) -> None:
    manager = _json_manager(tmp_path)
    access = Mock(side_effect=AssertionError("unexpected storage access"))
    monkeypatch.setattr(LocalFileStorageResource, "resolve_path", access)
    monkeypatch.setattr(LocalFileStorageResource, "atomic_write", access)
    with (
        dg.build_output_context(
            asset_key="population",
            partition_key=key,
            definition_metadata={"relative_path": template} if template else {},
        ) as output,
        dg.build_input_context(
            asset_key="population",
            upstream_output=output,
            partition_key=key,
            dagster_type=_STRING,
        ) as source,
    ):
        with pytest.raises(ValueError, match=r"read.*population"):
            manager.load_input(source)
        with pytest.raises(ValueError, match=r"write.*population"):
            manager.handle_output(output, "unsafe")
    access.assert_not_called()


@pytest.mark.parametrize("selection", [_EMPTY, _ONE, _MANY])
def test_ambiguous_outputs_rejected_before_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection: dg.PartitionKeyRange
) -> None:
    stage = Mock(side_effect=AssertionError("unexpected staging"))
    monkeypatch.setattr(LocalFileStorageResource, "atomic_write", stage)
    fixed = selection == _ONE
    with (
        dg.build_output_context(
            asset_key="population",
            asset_partitions_def=_STATES,
            asset_partition_key_range=selection,
            definition_metadata={"relative_path": "fixed.json"} if fixed else {},
        ) as context,
        pytest.raises(ValueError, match="partition_key" if fixed else "exactly one"),
    ):
        _json_manager(tmp_path).handle_output(context, "unsafe")
    stage.assert_not_called()


def test_failed_acquisition_identifies_selected_partition(tmp_path: Path) -> None:
    with (
        dg.build_input_context(
            asset_key="population",
            asset_partitions_def=_STATES,
            asset_partition_key_range=_ONE,
            dagster_type=_STRING,
        ) as context,
        pytest.raises(
            FileNotFoundError,
            match=(
                r"read.*population.*partition '02'.*Local.*"
                r"population/02\.json.*No such file"
            ),
        ),
    ):
        _json_manager(tmp_path).load_input(context)


def test_missing_output_serializer_without_explicit_location(tmp_path: Path) -> None:
    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path)
    )
    with (
        dg.build_output_context(asset_key="population", partition_key="02") as context,
        pytest.raises(
            ValueError, match=r"write.*population.*02.*Configure a serializer for str"
        ),
    ):
        manager.handle_output(context, "data")
    assert not list(tmp_path.iterdir())
