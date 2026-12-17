import gzip
import hashlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import dagster as dg
import pytest
from azure.core import MatchConditions

from cfc_dagster_utils.components.azure import AzureBlobInputComponent

DEST = "inputs/local.csv"
KEY = dg.AssetKey(["inputs", "stations"])
NAME = "reference/* literal.csv"
RESOURCE = "azure_blob_storage"
STATE = ".cfc-dagster-utils/azure"
RECORD = Path(STATE) / (hashlib.sha256(DEST.encode()).hexdigest() + ".json")
SIGNED_URL = "https://private.example/file?sig=SECRET"


def _settings(data: bytes) -> SimpleNamespace:
    return SimpleNamespace(
        content_md5=hashlib.md5(data, usedforsecurity=False).digest()
    )


class Storage:
    def __init__(self, account: str = "first", data: bytes = b"abcdef") -> None:
        self.data = data
        self.service = Mock(
            account_name=account,
            url=f"https://{account}.blob.core.windows.net/?sig=SECRET",
        )
        self.client = self.service.get_blob_client.return_value
        self.properties = SimpleNamespace(
            etag='"v1"', size=len(data), content_settings=_settings(data)
        )
        self.client.get_blob_properties.return_value = self.properties
        self.chunks = self.client.download_blob.return_value.chunks
        self.chunks.return_value = [data[:3], data[3:]] if data else []
        self.opens = self.closes = 0

    @contextmanager
    def get_client(self) -> Iterator[Mock]:
        self.opens += 1
        try:
            yield self.service
        finally:
            self.closes += 1


def _component(**updates: object) -> AzureBlobInputComponent:
    return AzureBlobInputComponent.model_validate(
        {
            "key": KEY,
            "container": "observations",
            "blob": NAME,
            "destination": DEST,
        }
        | updates
    )


def _asset(root: Path, component: AzureBlobInputComponent) -> dg.AssetsDefinition:
    context = replace(dg.ComponentTree.for_test().load_context, project_root=root)
    assets = component.build_defs(context).assets
    assert assets
    (asset,) = assets
    assert isinstance(asset, dg.AssetsDefinition)
    return asset


def _run(
    root: Path, storage: Storage, *, failure: bool = False, **updates: object
) -> dg.ExecuteInProcessResult:
    component = _component(**updates)
    reads = []

    @dg.asset(ins={"prepared": dg.AssetIn(key=component.key)})
    def consumer(prepared: Path) -> None:
        reads.append(prepared)
        assert prepared.is_absolute()
        assert prepared.read_bytes() == storage.data

    result = dg.materialize(
        [_asset(root, component), consumer],
        resources={component.resource_key: storage},
        raise_on_error=False,
    )
    assert result.success != failure
    events = str(result.all_events)
    assert "SECRET" not in events
    assert "private.example" not in events
    if failure:
        assert not reads
        assert not result.get_asset_materialization_events()
        assert component.key.to_user_string() in events
        assert component.destination in events
    else:
        assert reads == [root / component.destination]
    assert storage.opens == storage.closes
    return result


def test_selection_and_zero_length(tmp_path: Path) -> None:
    first, second = Storage(), Storage("second", b"")
    second.properties.content_settings.content_md5 = bytearray(
        second.properties.content_settings.content_md5
    )
    other = _component(
        key=dg.AssetKey("other"),
        resource_key="custom",
        destination="empty",
        blob="zero",
    )
    assets = [_asset(tmp_path, _component()), _asset(tmp_path, other)]
    for key in (KEY, other.key):
        result = dg.materialize(
            assets, resources={RESOURCE: first, "custom": second}, selection=[key]
        )
        assert result.success
        if key == KEY:
            assert second.opens == 0
            assert not (tmp_path / "empty").exists()
    assert first.opens == first.closes == second.opens == second.closes == 1
    inspections = 2
    for resource, name in ((first, NAME), (second, "zero")):
        resource.service.get_blob_client.assert_called_once_with(
            container="observations", blob=name
        )
        assert resource.client.get_blob_properties.call_count == inspections
        resource.client.download_blob.assert_called_once_with(
            etag=resource.properties.etag,
            match_condition=MatchConditions.IfNotModified,
            decompress=False,
        )
        resource.service.get_container_client.assert_not_called()
    assert (tmp_path / "empty").read_bytes() == b""


def _materialization(result: dg.ExecuteInProcessResult) -> dg.AssetMaterialization:
    (event,) = [
        e for e in result.get_asset_materialization_events() if e.asset_key == KEY
    ]
    assert event.materialization
    return event.materialization


def _version(result: dg.ExecuteInProcessResult) -> str:
    tags = _materialization(result).tags
    assert tags
    return tags["dagster/data_version"]


def test_download_preserves_gzip_encoded_bytes(tmp_path: Path) -> None:
    compressed = gzip.compress(b"station,temperature\nA,23\n")
    storage = Storage(data=compressed)
    storage.properties.content_settings.content_encoding = "gzip"

    def download(*, decompress: bool = True, **_: object) -> Mock:
        data = gzip.decompress(compressed) if decompress else compressed
        return Mock(chunks=Mock(return_value=[data]))

    storage.client.download_blob.side_effect = download
    result = _run(tmp_path, storage)
    assert (tmp_path / DEST).read_bytes() == compressed
    metadata = _materialization(result).metadata
    assert metadata["size_bytes"].value == len(compressed)
    assert (
        metadata["content_md5"].value
        == hashlib.md5(compressed, usedforsecurity=False).hexdigest()
    )


@pytest.mark.usefixtures("check_logs")
def test_version_independent_of_local_transfer(tmp_path: Path) -> None:
    storage = Storage()
    version = _version(_run(tmp_path, storage))
    storage.client.download_blob.assert_called_once()

    storage = Storage()
    storage.service.url = "https://FIRST.blob.core.windows.net:443/?sig=ROTATED_SECRET"
    assert _version(_run(tmp_path, storage)) == version
    storage.client.download_blob.assert_not_called()
    assert _version(_run(tmp_path, storage, download_policy="always")) == version
    storage.client.download_blob.assert_called_once()
    assert _version(_run(tmp_path, Storage(), destination="other.csv")) == version


def test_distinct_source_versions(tmp_path: Path) -> None:
    version = _version(_run(tmp_path, Storage()))
    storage = Storage()
    assert _version(_run(tmp_path, storage, container="other")) != version
    assert _version(_run(tmp_path, storage, blob="other.csv")) != version
    storage.service.account_name = "second"
    assert _version(_run(tmp_path, storage)) != version
    storage.service.account_name = "first"
    storage.service.url = "https://first.blob.core.usgovcloudapi.net/?sig=SECRET"
    assert _version(_run(tmp_path, storage)) != version
    storage.client.download_blob.assert_not_called()


@pytest.mark.parametrize("policy", ["if_changed", "always"])
@pytest.mark.parametrize(
    ("local", "remote"),
    [
        (None, b"abcdef"),
        (b"short", b"abcdef"),
        (b"edited", b"abcdef"),
        (b"abcdef", b"abcdef"),
        (None, b""),
        (b"", b""),
    ],
)
def test_local_file_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    local: bytes | None,
    remote: bytes,
) -> None:
    storage = Storage(data=remote)
    target = tmp_path / DEST
    if local is not None:
        target.parent.mkdir()
        target.write_bytes(local)
        os.utime(target, ns=(0, 0))
    before = target.stat() if local is not None else None
    digest = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", digest)

    monkeypatch.setattr(
        "cfc_dagster_utils.components.azure.perf_counter", Mock(side_effect=[1, 1.25])
    )
    result = _run(tmp_path, storage, download_policy=policy)
    should_hash = (
        policy == "if_changed" and local is not None and len(local) == len(remote)
    )
    assert digest.call_count == int(should_hash)
    if policy == "if_changed" and local == remote:
        storage.client.download_blob.assert_not_called()
        assert before is not None
        assert target.stat().st_ino == before.st_ino
        assert target.stat().st_mtime_ns == before.st_mtime_ns
    else:
        storage.client.download_blob.assert_called_once_with(
            etag=storage.properties.etag,
            match_condition=MatchConditions.IfNotModified,
            decompress=False,
        )
        if before:
            assert target.stat().st_ino != before.st_ino
    assert target.read_bytes() == remote
    assert set(tmp_path.rglob("*")) == {target.parent, target}
    metadata = {k: v.value for k, v in _materialization(result).metadata.items()}
    # The filesystem IO manager adds its own output path.
    assert isinstance(metadata.pop("path"), str)
    downloaded = storage.client.download_blob.called
    assert metadata == {
        "destination": DEST,
        "size_bytes": len(remote),
        "downloaded_bytes": len(remote) if downloaded else 0,
        "action": "downloaded" if downloaded else "reused",
        "download_policy": policy,
        "content_md5": hashlib.md5(remote, usedforsecurity=False).hexdigest(),
        "duration_ms": 250.0,
    }


def test_reuse_after_etag_change(tmp_path: Path) -> None:
    version = _version(_run(tmp_path, Storage()))
    target = tmp_path / DEST
    before = target.stat()
    storage = Storage()
    storage.properties.etag = '"v2"'
    assert _version(_run(tmp_path, storage)) != version
    inspections = 2
    assert storage.client.get_blob_properties.call_count == inspections
    storage.client.download_blob.assert_not_called()
    assert target.stat().st_ino == before.st_ino
    assert target.stat().st_mtime_ns == before.st_mtime_ns
    assert target.read_bytes() == b"abcdef"


def test_preserved_timestamp_edit(tmp_path: Path) -> None:
    _run(tmp_path, Storage())
    target = tmp_path / DEST
    timestamp = target.stat().st_mtime_ns
    target.write_bytes(b"edited")
    os.utime(target, ns=(timestamp, timestamp))
    storage = Storage()
    _run(tmp_path, storage)
    storage.client.download_blob.assert_called_once()
    assert target.read_bytes() == b"abcdef"


def test_legacy_files_ignored(tmp_path: Path) -> None:
    target = tmp_path / DEST
    record = tmp_path / RECORD
    record.parent.mkdir(parents=True)
    target.parent.mkdir()
    old_id = uuid4()
    legacy = {
        record: b'{"schema_version":1,"asset_key":["other"]}',
        record.with_suffix(".pending.json"): b"{",
        target.with_name(f".{old_id}.previous"): b"backup",
        target.with_name(f".{old_id}.stage"): b"orphan",
        target.with_name("unrelated.csv"): b"mine",
    }
    for path, contents in legacy.items():
        path.write_bytes(contents)
    before = set(tmp_path.rglob("*"))
    timestamps = {path: path.stat().st_mtime_ns for path in legacy}
    target.write_bytes(b"old")
    storage = Storage()
    _run(tmp_path, storage)
    _run(tmp_path, storage)
    storage.client.download_blob.assert_called_once()
    assert target.read_bytes() == b"abcdef"
    assert set(tmp_path.rglob("*")) == before | {target}
    for path, contents in legacy.items():
        assert path.read_bytes() == contents
        assert path.stat().st_mtime_ns == timestamps[path]


@pytest.mark.parametrize("policy", ["if_changed", "always"])
@pytest.mark.parametrize("kind", ["directory", "fifo", "file_parent"])
def test_nonregular_destination(tmp_path: Path, policy: str, kind: str) -> None:
    target = tmp_path / DEST
    if kind == "file_parent":
        target.parent.write_bytes(b"mine")
    elif kind == "directory":
        target.mkdir(parents=True)
    else:
        target.parent.mkdir()
        os.mkfifo(target)
    before = set(tmp_path.rglob("*"))
    storage = Storage()
    _run(tmp_path, storage, failure=True, download_policy=policy)
    assert set(tmp_path.rglob("*")) == before
    assert storage.opens == 0


def test_symlink_root(tmp_path: Path) -> None:
    root = tmp_path / "project"
    other = tmp_path / "other"
    other.mkdir()
    root.symlink_to(other)
    _run(root, Storage(), failure=True)
    assert root.is_symlink()
    assert not list(other.iterdir())


@pytest.mark.parametrize("path", ["inputs", DEST])
@pytest.mark.parametrize("outside", [True, False])
def test_links(tmp_path: Path, path: str, *, outside: bool) -> None:
    root = tmp_path / "project"
    link = root / path
    link.parent.mkdir(parents=True)
    other = (tmp_path if outside else root) / "other"
    if path == DEST:
        other.write_bytes(b"mine")
    else:
        other.mkdir()
    link.symlink_to(other)
    before = set(tmp_path.rglob("*"))
    _run(root, Storage(), failure=True)
    assert set(tmp_path.rglob("*")) == before
    assert link.is_symlink()


def test_parent_swapped_during_download(tmp_path: Path) -> None:
    target = tmp_path / DEST
    target.parent.mkdir()
    target.write_bytes(b"old")
    moved = tmp_path / "moved"
    other = tmp_path / "other"
    other.mkdir()
    storage = Storage()

    def swap_parent() -> Iterator[bytes]:
        yield b"abc"
        target.parent.rename(moved)
        (stage,) = moved.glob("*.stage")
        (other / stage.name).write_bytes(b"unrelated")
        target.parent.symlink_to(other)
        yield b"def"

    storage.chunks.side_effect = swap_parent
    result = _run(tmp_path, storage, failure=True)
    assert "publish file" in str(result.all_events)
    assert target.parent.is_symlink()
    assert list(moved.iterdir()) == [moved / target.name]
    assert (moved / target.name).read_bytes() == b"old"
    (unrelated,) = other.iterdir()
    assert unrelated.read_bytes() == b"unrelated"


def test_stage_swapped_during_download(tmp_path: Path) -> None:
    target = tmp_path / DEST
    target.parent.mkdir()
    target.write_bytes(b"old")
    other = tmp_path / "other"
    other.write_bytes(b"mine")
    storage = Storage()

    def swap_stage() -> Iterator[bytes]:
        yield b"abc"
        (stage,) = target.parent.glob("*.stage")
        stage.unlink()
        stage.symlink_to(other)
        yield b"def"

    storage.chunks.side_effect = swap_stage
    result = _run(tmp_path, storage, failure=True)
    assert "publish file" in str(result.all_events)
    assert target.read_bytes() == b"old"
    assert other.read_bytes() == b"mine"
    (link,) = target.parent.glob("*.stage")
    assert link.is_symlink()


@pytest.mark.parametrize("policy", ["if_changed", "always"])
def test_target_swapped_during_recheck(tmp_path: Path, policy: str) -> None:
    target = tmp_path / DEST
    target.parent.mkdir()
    target.write_bytes(b"abcdef")
    other = tmp_path / "other"
    other.write_bytes(b"mine")
    storage = Storage()

    def inspect() -> SimpleNamespace:
        if storage.client.get_blob_properties.call_count > 1:
            target.unlink()
            target.symlink_to(other)
        return storage.properties

    storage.client.get_blob_properties.side_effect = inspect
    _run(tmp_path, storage, failure=True, download_policy=policy)
    assert storage.client.download_blob.call_count == int(policy == "always")
    assert target.is_symlink()
    assert other.read_bytes() == b"mine"
    assert list(target.parent.iterdir()) == [target]


def _broken_stream() -> Iterator[bytes]:
    yield b"abc"
    raise OSError(SIGNED_URL)


@pytest.mark.parametrize("policy", ["if_changed", "always"])
@pytest.mark.parametrize(
    "invalid",
    [
        {"etag": ""},
        {"etag": None},
        {"size": None},
        {"size": -1},
        {"size": 6.0},
        {"content_settings": None},
        {"content_settings": SimpleNamespace()},
        {"content_settings": SimpleNamespace(content_md5=None)},
        {"content_settings": SimpleNamespace(content_md5="1234567890123456")},
        {"content_settings": SimpleNamespace(content_md5=b"x" * 15)},
        {"content_settings": SimpleNamespace(content_md5=b"x" * 17)},
    ],
)
def test_invalid_properties_before_local_writes(
    tmp_path: Path, policy: str, invalid: dict[str, object]
) -> None:
    storage = Storage()
    vars(storage.properties).update(invalid)
    result = _run(tmp_path, storage, download_policy=policy, failure=True)
    storage.client.get_blob_properties.assert_called_once()
    storage.client.download_blob.assert_not_called()
    assert not list(tmp_path.iterdir())
    events = str(result.all_events)
    assert "inspect blob" in events
    if "content_settings" in invalid:
        assert NAME in events
        assert "producer" in events
        assert "whole-blob Content-MD5" in events


@pytest.mark.parametrize("policy", ["if_changed", "always"])
@pytest.mark.parametrize("final", [False, True])
def test_missing_settings_diagnostics(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    policy: str,
    *,
    final: bool,
) -> None:
    _run(tmp_path, Storage(), blob=SIGNED_URL)
    storage = Storage()
    missing = SimpleNamespace(etag='"v1"', size=6)
    storage.client.get_blob_properties.side_effect = (
        [storage.properties, missing] if final else [missing]
    )
    result = _run(
        tmp_path, storage, blob=SIGNED_URL, download_policy=policy, failure=True
    )
    output = str(result.all_events) + str(capfd.readouterr()) + caplog.text
    assert ("recheck blob" if final else "inspect blob") in output
    assert "/file" in output
    assert "whole-blob Content-MD5" in output
    assert "SECRET" not in output
    assert "private.example" not in output
    assert storage.client.download_blob.call_count == int(final and policy == "always")
    assert (tmp_path / DEST).read_bytes() == b"abcdef"


@pytest.mark.parametrize("policy", ["if_changed", "always"])
@pytest.mark.parametrize(
    "change",
    [{"etag": '"v2"'}, {"size": 7}, {"content_settings": _settings(b"edited")}],
)
def test_remote_drift(tmp_path: Path, policy: str, change: dict[str, object]) -> None:
    _run(tmp_path, Storage())
    target = tmp_path / DEST
    before = target.stat()
    storage = Storage()
    final = SimpleNamespace(**(vars(storage.properties) | change))
    storage.client.get_blob_properties.side_effect = [storage.properties, final]
    result = _run(tmp_path, storage, download_policy=policy, failure=True)
    assert "recheck blob" in str(result.all_events)
    assert storage.client.download_blob.call_count == int(policy == "always")
    assert target.stat().st_ino == before.st_ino
    assert target.stat().st_mtime_ns == before.st_mtime_ns
    assert target.read_bytes() == b"abcdef"
    assert list(target.parent.iterdir()) == [target]


def _apply_fault(storage: Storage, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    properties = storage.client.get_blob_properties
    if fault == "denied":
        properties.side_effect = PermissionError(SIGNED_URL)
    elif fault == "missing":
        properties.side_effect = FileNotFoundError(SIGNED_URL)
    elif fault == "condition":
        storage.client.download_blob.side_effect = RuntimeError(SIGNED_URL)
    elif fault == "interrupted":
        storage.chunks.side_effect = _broken_stream
    elif fault == "short":
        storage.chunks.return_value = [b"abc"]
        storage.properties.content_settings = _settings(b"abc")
    elif fault == "oversized":
        storage.chunks.return_value = [b"abc", b"defg"]
        storage.properties.content_settings = _settings(b"abcdefg")
    elif fault == "corrupt":
        storage.chunks.return_value = [b"abc", b"deg"]
    elif fault == "disappeared":
        properties.side_effect = [storage.properties, FileNotFoundError(SIGNED_URL)]
    else:
        monkeypatch.setattr(os, "replace", Mock(side_effect=OSError(SIGNED_URL)))


@pytest.fixture
def check_logs(
    capfd: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> Iterator[None]:
    yield
    output = str(capfd.readouterr()) + caplog.text
    assert "SECRET" not in output
    assert "private.example" not in output


@pytest.mark.usefixtures("check_logs")
@pytest.mark.parametrize("policy", ["if_changed", "always"])
@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize(
    "fault",
    [
        "denied",
        "missing",
        "condition",
        "interrupted",
        "short",
        "oversized",
        "corrupt",
        "disappeared",
        "replace",
    ],
)
def test_failed_transfer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    policy: str,
    *,
    existing: bool,
) -> None:
    target = tmp_path / DEST
    if existing:
        target.parent.mkdir()
        target.write_bytes(b"old")
    storage = Storage()
    _apply_fault(storage, fault, monkeypatch)
    result = _run(tmp_path, storage, failure=True, download_policy=policy)
    if fault == "replace":
        assert "publish file" in str(result.all_events)
    if fault in {"denied", "missing"}:
        storage.client.download_blob.assert_not_called()
    else:
        storage.client.download_blob.assert_called_once_with(
            etag=storage.properties.etag,
            match_condition=MatchConditions.IfNotModified,
            decompress=False,
        )
    if existing:
        assert target.read_bytes() == b"old"
        assert set(tmp_path.rglob("*")) == {target, target.parent}
    else:
        assert set(tmp_path.rglob("*")) <= {target.parent}


@pytest.mark.parametrize("policy", ["if_changed", "always"])
def test_offline_matching_copy(tmp_path: Path, policy: str) -> None:
    _run(tmp_path, Storage())
    storage = Storage()
    storage.client.get_blob_properties.side_effect = PermissionError
    _run(tmp_path, storage, download_policy=policy, failure=True)
    storage.client.get_blob_properties.assert_called_once()
    storage.client.download_blob.assert_not_called()
    assert (tmp_path / DEST).read_bytes() == b"abcdef"


@pytest.mark.parametrize("key", ["input", "raw/estación", "raw/2026 summary"])
def test_preserve_asset_key(tmp_path: Path, key: str) -> None:
    resolved = dg.AssetKey.from_user_string(key)

    @dg.asset(ins={"prepared": dg.AssetIn(key=resolved)})
    def reader(prepared: Path) -> None:
        assert prepared.read_bytes() == b"abcdef"

    result = dg.materialize(
        [_asset(tmp_path, _component(key=resolved)), reader],
        resources={RESOURCE: Storage()},
    )
    assert resolved in {
        event.asset_key for event in result.get_asset_materialization_events()
    }


@pytest.mark.parametrize("in_memory", [False, True])
def test_consumer_follows_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, in_memory: bool
) -> None:
    received = []

    @dg.asset(ins={"stations": dg.AssetIn(key_prefix="inputs")})
    def reader(stations: Path) -> None:
        received.append((stations, stations.read_bytes()))

    execute = dg.materialize_to_memory if in_memory else dg.materialize
    for destination, data in [(DEST, b"original"), ("Other/Stations.csv", b"new")]:
        monkeypatch.chdir(tmp_path)
        source = _asset(Path("project"), _component(destination=destination))
        monkeypatch.chdir(tmp_path.parent)
        result = execute([source, reader], resources={RESOURCE: Storage(data=data)})
        assert result.success
        assert received[-1] == (tmp_path / "project" / destination, data)


def test_output_failure_preserves_publication(tmp_path: Path) -> None:
    storage = Storage()
    attempted = []

    class FailingManager(dg.IOManager):
        def handle_output(self, context: dg.OutputContext, obj: object) -> None:
            attempted.append((context.asset_key, obj))
            raise OSError

        def load_input(self, context: dg.InputContext) -> object:
            pytest.fail(f"Unexpected load for {context.asset_key}")

    result = dg.materialize(
        [_asset(tmp_path, _component())],
        resources={RESOURCE: storage, "io_manager": FailingManager()},
        raise_on_error=False,
    )
    assert attempted == [(KEY, tmp_path / DEST)]
    assert not result.success
    assert not result.get_asset_materialization_events()
    assert (tmp_path / DEST).read_bytes() == b"abcdef"
    _run(tmp_path, storage)
    storage.client.download_blob.assert_called_once()
    assert set(tmp_path.rglob("*")) == {tmp_path / "inputs", tmp_path / DEST}
