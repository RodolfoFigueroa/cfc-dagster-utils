import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import Mock

import dagster as dg
import pytest

from cfc_dagster_utils.exceptions import FileIntegrityError
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.json import JSONSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

if TYPE_CHECKING:
    from cfc_dagster_utils.serializers import FileSerializer

_KEY = dg.AssetKey(["census", "population"])
_DEFAULT = "census/population.json"
_VALUE = dg.DagsterType(
    type_check_fn=lambda _context, _value: True, name="JSONValue", typing_type=object
)
_PATH = dg.DagsterType(
    type_check_fn=lambda _context, value: isinstance(value, Path),
    name="CheckedJSONPath",
    typing_type=Path,
)


def _manager(root: Path) -> FileIOManager:
    return FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=root),
        serializer=JSONSerializer(),
    )


def _load(
    manager: FileIOManager,
    metadata: Mapping[str, str | int] | None = None,
    *,
    key: dg.AssetKey = _KEY,
    as_path: bool = False,
) -> object:
    with (
        dg.build_output_context(
            asset_key=key, definition_metadata=metadata
        ) as upstream,
        dg.build_input_context(
            asset_key=key,
            upstream_output=upstream,
            dagster_type=_PATH if as_path else _VALUE,
        ) as context,
    ):
        return manager.load_input(context)


@pytest.mark.parametrize(
    "value", [{"á": [1, None]}, [], ["two", {}], "02", 0, -1.2, True, None]
)
def test_json_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    direct = tmp_path / "standalone"
    serializer: FileSerializer[object, object] = JSONSerializer()
    assert serializer.default_extension == ".json"
    with monkeypatch.context() as patched:
        patched.setattr(
            json, "load", Mock(side_effect=AssertionError("unexpected decode"))
        )
        serializer.write(value, direct)
        with dg.build_output_context(asset_key=_KEY) as context:
            _manager(tmp_path).handle_output(context, value)
            assert context.get_logged_metadata() == {
                "relative_path": dg.MetadataValue.text(_DEFAULT),
                "format": dg.MetadataValue.text("json"),
                "size_bytes": dg.MetadataValue.int(
                    (tmp_path / _DEFAULT).stat().st_size
                ),
            }
    assert direct.read_bytes() == (tmp_path / _DEFAULT).read_bytes()
    assert json.loads(direct.read_bytes()) == serializer.read(direct) == value
    assert _load(_manager(tmp_path)) == value
    assert _load(_manager(tmp_path), as_path=True) == tmp_path / _DEFAULT


@pytest.mark.parametrize(
    "value", [object(), (2, 3), {"nested": {1: 2}}, [b"raw"], float("nan")]
)
def test_unsupported_values(tmp_path: Path, value: object) -> None:
    with pytest.raises(TypeError):
        JSONSerializer().write(value, tmp_path / "direct")
    with dg.build_output_context(asset_key=_KEY) as context:
        with pytest.raises(TypeError, match=r"write.*population"):
            _manager(tmp_path).handle_output(context, value)
        assert not context.get_logged_metadata()
    assert not (tmp_path / _DEFAULT).exists()


class _Text:
    default_extension: ClassVar[str] = ".txt"

    def read(self, path: Path) -> str:
        return path.read_text(encoding="ascii")

    def write(self, value: str, path: Path) -> None:
        path.write_text(value, encoding="ascii")
        if not path.stat().st_size:
            msg = "Empty text"
            raise ValueError(msg)


@pytest.mark.parametrize("explicit", [None, "nested/other.bin"])
def test_structural_serializer(tmp_path: Path, explicit: str | None) -> None:
    serializer: FileSerializer[str, str] = _Text()
    manager = FileIOManager(
        file_storage_resource=LocalFileStorageResource(root_directory=tmp_path),
        serializer=serializer,
    )
    key = dg.AssetKey(["data.v1", "01.1.01"])
    metadata = {"relative_path": explicit} if explicit else {}
    relative = explicit or "data.v1/01.1.01.txt"
    with dg.build_output_context(
        asset_key=key, definition_metadata=metadata
    ) as context:
        manager.handle_output(context, "hello")
        assert context.get_logged_metadata() == {
            "relative_path": dg.MetadataValue.text(relative),
            "format": dg.MetadataValue.text("_Text"),
            "size_bytes": dg.MetadataValue.int(5),
        }
    assert _load(manager, metadata, key=key) == "hello"
    assert _load(manager, metadata, key=key, as_path=True) == tmp_path / relative
    with dg.build_output_context(
        asset_key=key, definition_metadata=metadata
    ) as context:
        with pytest.raises(UnicodeEncodeError, match=r"write.*01.1.01"):
            manager.handle_output(context, "México")
        assert not context.get_logged_metadata()
    assert _load(manager, metadata, key=key) == "hello"


@pytest.mark.parametrize("part", ["..", ".", "a/b", r"a\b", "/absolute", "C:drive"])
def test_unsafe_asset_segments(tmp_path: Path, part: str) -> None:
    key = dg.AssetKey(["census", part])
    manager = _manager(tmp_path)
    with (
        dg.build_output_context(asset_key=key) as context,
        pytest.raises(ValueError, match=r"write"),
    ):
        manager.handle_output(context, "data")
    with pytest.raises(ValueError, match=r"read"):
        _load(manager, key=key)
    assert not list(tmp_path.iterdir())


def test_checked_path_and_integrity_before_decode(tmp_path: Path) -> None:
    source = tmp_path / "external.data"
    source.write_text("invalid JSON")
    metadata = {"relative_path": source.name}
    manager = _manager(tmp_path)
    assert _load(manager, metadata, as_path=True) == source
    for check in ({"expected_size_bytes": 0}, {"expected_sha256": "0" * 64}):
        with pytest.raises(FileIntegrityError):
            _load(manager, {**metadata, **check})
    with pytest.raises(json.JSONDecodeError, match=r"read.*population.*external.data"):
        _load(manager, metadata)


@pytest.mark.parametrize("failure", ["serialize", "validate", "replace"])
def test_failed_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    target = tmp_path / _DEFAULT
    target.parent.mkdir()
    target.write_bytes(b'"old"')
    with (
        dg.build_output_context(asset_key=_KEY) as context,
        monkeypatch.context() as patch,
    ):
        if failure == "serialize":
            patch.setattr(json, "dump", Mock(side_effect=TypeError("serialize")))
            expected = TypeError
        elif failure == "validate":
            patch.setattr(json, "dump", Mock())
            expected = ValueError
        else:
            patch.setattr(os, "replace", Mock(side_effect=PermissionError("replace")))
            expected = PermissionError
        with pytest.raises(expected, match=r"write.*population"):
            _manager(tmp_path).handle_output(context, "new")
        assert not context.get_logged_metadata()
    assert list(target.parent.iterdir()) == [target]
    assert target.read_bytes() == b'"old"'
    assert _load(_manager(tmp_path)) == "old"


def test_fresh_worker_after_downstream_failure(tmp_path: Path) -> None:
    attempts = []

    @dg.asset(key=_KEY, io_manager_key="json_file")
    def population() -> dict:
        attempts.append("write")
        return {"state": "02"}

    @dg.asset(ins={"source": dg.AssetIn(key=_KEY)})
    def consume(source: dict) -> str:
        attempts.append("read")
        if attempts.count("read") == 1:
            msg = "later step failed"
            raise RuntimeError(msg)
        return source["state"]

    assets = [population, consume]
    failed = dg.materialize(
        assets,
        resources={"json_file": _manager(tmp_path), "io_manager": dg.mem_io_manager},
        raise_on_error=False,
    )
    assert not failed.success
    assert json.loads((tmp_path / _DEFAULT).read_bytes()) == {"state": "02"}
    retry = dg.materialize(
        assets,
        resources={"json_file": _manager(tmp_path), "io_manager": dg.mem_io_manager},
        selection=[consume],
    )
    assert retry.output_for_node("consume") == "02"
    assert attempts == ["write", "read", "read"]
