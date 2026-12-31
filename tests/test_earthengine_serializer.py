from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import dagster as dg
import ee
import pytest
from ee.apitestcase import GetAlgorithms

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers import earthengine
from cfc_dagster_utils.serializers.earthengine import EarthEngineSerializer
from cfc_dagster_utils.serializers.json import JSONSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

if TYPE_CHECKING:
    from cfc_dagster_utils.serializers import FileSerializer

_KEY = dg.AssetKey("region")
_EXPRESSION = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, ee.ComputedObject),
    name="EarthEngineExpression",
    typing_type=ee.ComputedObject,
)
_PATH = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, Path),
    name="EarthEnginePath",
    typing_type=Path,
)


def _manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=EarthEngineSerializer(),
    )


def test_definitions_are_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbidden = Mock(side_effect=AssertionError("Unexpected Earth Engine call"))
    monkeypatch.setattr(ee, "Authenticate", forbidden)
    monkeypatch.setattr(ee, "Initialize", forbidden)
    monkeypatch.setattr(ee.data, "getAlgorithms", forbidden)
    monkeypatch.setattr(ee.data, "computeValue", forbidden)

    @dg.asset(io_manager_key="expressions")
    def region() -> ee.ComputedObject:
        return ee.ComputedObject(None, None, "region")

    definitions = dg.Definitions(
        assets=[region], resources={"expressions": _manager(tmp_path)}
    )
    dg.Definitions.validate_loadable(definitions)
    forbidden.assert_not_called()


def test_standalone_round_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use the SDK's local algorithm catalog instead of fetching it from Earth Engine.
    monkeypatch.setattr(ee.data, "getAlgorithms", GetAlgorithms)
    serializer: FileSerializer[ee.ComputedObject, ee.ComputedObject] = (
        EarthEngineSerializer()
    )
    assert serializer.default_extension == ".json"
    path = tmp_path / "expression.json"
    try:
        for value in (
            ee.ComputedObject(None, None, "region"),
            ee.Image(3),
            ee.Geometry.Point([-99, 19]),
        ):
            serializer.write(value, path)
            assert isinstance(JSONSerializer().read(path), dict)
            result = serializer.read(path)
            assert isinstance(result, type(value))
            assert result.serialize() == value.serialize()
    finally:
        ee.Reset()


@pytest.mark.parametrize("explicit", [None, "custom/expression.data"])
def test_managed_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: str | None
) -> None:
    manager = _manager(tmp_path)
    metadata = {"relative_path": explicit} if explicit else {}
    location = explicit or "region.json"
    path = tmp_path / location
    value = ee.ComputedObject(None, None, "region")
    with dg.build_output_context(
        asset_key=_KEY, definition_metadata=metadata
    ) as output:
        with monkeypatch.context() as patch:
            patch.setattr(ee.deserializer, "decode", Mock(side_effect=AssertionError))
            manager.handle_output(output, value)
            assert output.get_logged_metadata() == {
                "format": dg.MetadataValue.text("earthengine"),
                "relative_path": dg.MetadataValue.text(location),
                "size_bytes": dg.MetadataValue.int(path.stat().st_size),
            }
            with dg.build_input_context(
                asset_key=_KEY, upstream_output=output, dagster_type=_PATH
            ) as context:
                assert manager.load_input(context) == path
        with dg.build_input_context(
            asset_key=_KEY, upstream_output=output, dagster_type=_EXPRESSION
        ) as context:
            result = manager.load_input(context)
            assert isinstance(result, ee.ComputedObject)
            assert result.serialize() == value.serialize()


def test_invalid_options_and_types(tmp_path: Path) -> None:
    options = {"pretty": True}
    with pytest.raises(TypeError):
        EarthEngineSerializer(**options)
    for value in ({"type": "Image"}, object()):
        with (
            dg.build_output_context(asset_key=_KEY) as output,
            pytest.raises(TypeError, match=r"ee\.ComputedObject"),
        ):
            _manager(tmp_path).handle_output(output, value)
    assert not list(tmp_path.iterdir())
    path = tmp_path / "constant.json"
    path.write_text('{"result":"0","values":{"0":{"constantValue":3}}}')
    with pytest.raises(TypeError, match=r"ee\.ComputedObject"):
        EarthEngineSerializer().read(path)


@pytest.mark.parametrize("failure", ["serialize", "empty", "unreadable"])
def test_failed_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    target = tmp_path / "region.json"
    target.write_bytes(b"previous")
    value = ee.ComputedObject(None, None, "region")
    if failure == "serialize":
        monkeypatch.setattr(value, "serialize", Mock(side_effect=TypeError("encode")))
        expected = TypeError
    elif failure == "empty":
        monkeypatch.setattr(value, "serialize", Mock(return_value=""))
        expected = ValueError
    else:
        monkeypatch.setattr(
            earthengine, "validate_candidate", Mock(side_effect=PermissionError("read"))
        )
        expected = PermissionError
    with dg.build_output_context(asset_key=_KEY) as output:
        with pytest.raises(expected, match=r"write.*region"):
            _manager(tmp_path).handle_output(output, value)
        assert not output.get_logged_metadata()
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"previous"
