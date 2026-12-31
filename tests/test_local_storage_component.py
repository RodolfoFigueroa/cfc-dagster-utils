import json
import stat
import sys
from pathlib import Path
from unittest.mock import Mock

import dagster as dg
import pytest

from cfc_dagster_utils.components.storage import LocalFileStorageComponent
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.csv import CSVSerializer
from cfc_dagster_utils.serializers.earthengine import EarthEngineSerializer
from cfc_dagster_utils.serializers.geospatial import (
    GeoJSONSerializer,
    GeoPackageSerializer,
)
from cfc_dagster_utils.serializers.json import JSONSerializer
from cfc_dagster_utils.serializers.parquet import (
    GeoParquetSerializer,
    ParquetSerializer,
)
from cfc_dagster_utils.serializers.xarray import NetCDFSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource
from tests.storage_defs import load_storage_defs

_COMPONENT = "cfc_dagster_utils.components.storage.LocalFileStorageComponent"
_SHARED_MODE = 0o640


def _yaml_resources(tmp_path: Path) -> dict[str, object]:
    definitions = load_storage_defs(
        tmp_path,
        f"""
type: {_COMPONENT}
attributes:
  resource_key: sources
  root_directory: {tmp_path / "inputs"}
  io_managers:
    source_file: {{}}
    source_json: {{serializer: json}}
---
type: {_COMPONENT}
attributes:
  resource_key: retained
  root_directory: {tmp_path / "outputs"}
  file_mode: "0640"
  io_managers:
    output_json: {{serializer: json}}
""",
    )
    assert not definitions.assets
    assert definitions.resources is not None
    return dict(definitions.resources)


def test_local_loading_shares_one_resource_per_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ("csv", "parquet", "geospatial", "earthengine", "xarray"):
        monkeypatch.setitem(
            sys.modules, f"cfc_dagster_utils.serializers.{module}", None
        )
    for method in ("resolve_path", "atomic_write"):
        monkeypatch.setattr(
            LocalFileStorageResource, method, Mock(side_effect=AssertionError)
        )
    resources = _yaml_resources(tmp_path)
    assert not (tmp_path / "inputs").exists()
    assert not (tmp_path / "outputs").exists()
    for key, storage, serializer in [
        ("source_file", "sources", type(None)),
        ("source_json", "sources", JSONSerializer),
        ("output_json", "retained", JSONSerializer),
    ]:
        manager = resources[key]
        assert isinstance(manager, FileIOManager)
        assert isinstance(manager.serializer, serializer)
        assert manager.file_storage_resource is resources[storage]
    assert resources["sources"] is not resources["retained"]


@pytest.mark.parametrize("registration", ["yaml", "python"])
def test_equivalent_local_assets(tmp_path: Path, registration: str) -> None:
    resources: dict[str, object]
    if registration == "yaml":
        resources = _yaml_resources(tmp_path)
    else:
        inputs = LocalFileStorageResource(root_directory=tmp_path / "inputs")
        outputs = LocalFileStorageResource(
            root_directory=tmp_path / "outputs", file_mode=_SHARED_MODE
        )
        resources = {
            "sources": inputs,
            "retained": outputs,
            "source_file": FileIOManager(file_storage_resource=inputs),
            "source_json": FileIOManager(
                file_storage_resource=inputs, serializer=JSONSerializer()
            ),
            "output_json": FileIOManager(
                file_storage_resource=outputs, serializer=JSONSerializer()
            ),
        }

    original = tmp_path / "inputs" / "value.json"
    original.parent.mkdir()
    original.write_text('"02"')
    source = dg.AssetSpec("raw", metadata={"relative_path": "value.json"})

    @dg.asset(
        ins={"raw": dg.AssetIn(input_manager_key="source_file")},
        io_manager_key="output_json",
    )
    def value(raw: Path, sources: LocalFileStorageResource) -> dict:
        assert raw == sources.resolve_path("value.json") == original
        return {"state": json.loads(raw.read_bytes())}

    @dg.asset(ins={"decoded": dg.AssetIn(key="value")})
    def consumer(decoded: dict, retained: LocalFileStorageResource) -> str:
        file = retained.resolve_path("value.json")
        assert file == tmp_path / "outputs" / "value.json"
        assert stat.S_IMODE(file.stat().st_mode) == _SHARED_MODE
        assert decoded == json.loads(file.read_bytes())
        return decoded["state"]

    assets = [source, value, consumer]
    resources["io_manager"] = dg.mem_io_manager
    dg.Definitions.validate_loadable(dg.Definitions(assets=assets, resources=resources))
    assert dg.materialize(assets, resources=resources, selection=[value]).success
    result = dg.materialize(assets, resources=resources, selection=[consumer])
    assert result.output_for_node("consumer") == "02"
    assert original.read_text() == '"02"'


@pytest.mark.parametrize("mode", ["0640", "0o640", '"0640"'])
def test_yaml_file_mode(mode: str) -> None:
    storage = LocalFileStorageComponent.resolve_from_yaml(f"""
resource_key: retained
root_directory: outputs
file_mode: {mode}
""").create_resource()
    assert storage.file_mode == _SHARED_MODE


@pytest.mark.parametrize("mode", ["true", "640", "-1", "0o4640"])
def test_invalid_yaml_file_mode(mode: str) -> None:
    with pytest.raises(ValueError, match="file_mode"):
        LocalFileStorageComponent.resolve_from_yaml(f"""
resource_key: retained
root_directory: outputs
file_mode: {mode}
""").create_resource()


@pytest.mark.parametrize(
    ("identifier", "constructor"),
    [
        ("csv", CSVSerializer),
        ("parquet", ParquetSerializer),
        ("geoparquet", GeoParquetSerializer),
        ("geopackage", GeoPackageSerializer),
        ("geojson", GeoJSONSerializer),
        ("json", JSONSerializer),
        ("earthengine", EarthEngineSerializer),
        ("netcdf", NetCDFSerializer),
    ],
)
def test_builtin_defaults(tmp_path: Path, identifier: str, constructor: type) -> None:
    definitions = load_storage_defs(
        tmp_path,
        f"""
type: {_COMPONENT}
attributes:
  resource_key: retained
  root_directory: {tmp_path / "root"}
  io_managers:
    data: {{serializer: {identifier}}}
""",
    )
    assert definitions.resources is not None
    manager = definitions.resources["data"]
    assert isinstance(manager, FileIOManager)
    assert isinstance(manager.serializer, constructor)
    assert vars(manager.serializer) == vars(constructor())
    assert not (tmp_path / "root").exists()


def test_options_match_python_constructors(tmp_path: Path) -> None:
    definitions = load_storage_defs(
        tmp_path,
        f"""
type: {_COMPONENT}
attributes:
  resource_key: retained
  root_directory: {tmp_path / "root"}
  io_managers:
    text:
      serializer: csv
      serializer_options:
        delimiter: "|"
        encoding: latin-1
        dtype: {{code: string}}
        index: true
        index_col: 0
    data:
      serializer: parquet
      serializer_options: {{compression: null, index: true}}
    spatial:
      serializer: geoparquet
      serializer_options: {{compression: gzip, index: false}}
""",
    )
    expected = {
        "text": CSVSerializer(
            delimiter="|",
            encoding="latin-1",
            dtype={"code": "string"},
            index=True,
            index_col=0,
        ),
        "data": ParquetSerializer(compression=None, index=True),
        "spatial": GeoParquetSerializer(compression="gzip", index=False),
    }
    assert definitions.resources is not None
    for key, serializer in expected.items():
        assert definitions.resources[key].serializer == serializer


@pytest.mark.parametrize(
    ("manager", "message"),
    [
        ("data: {serializer: custom.Serializer}", "Unknown serializer"),
        ("data: {serializer_options: {index: true}}", "requires a serializer"),
        (
            "data: {serializer: json, serializer_options: {index: true}}",
            "JSONSerializer",
        ),
        (
            "data: {serializer: csv, serializer_options: {compression: gzip}}",
            "compression",
        ),
        ('data: {serializer: csv, serializer_options: {index: "true"}}', "boolean"),
        ("data: {serializer: parquet, serializer_options: {index: null}}", "boolean"),
        (
            "data: {serializer: geoparquet, serializer_options: {compression: 0}}",
            "compression",
        ),
        ("retained: {}", "different"),
    ],
)
def test_invalid_configuration(manager: str, message: str) -> None:
    component = LocalFileStorageComponent.resolve_from_yaml(f"""
resource_key: retained
root_directory: root
io_managers:
  {manager}
""")
    with pytest.raises((ValueError, TypeError), match=message):
        dg.build_defs_for_component(component)
