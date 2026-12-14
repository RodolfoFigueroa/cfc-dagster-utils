import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch as mock_patch
from uuid import UUID

import dagster as dg
import pytest
from azure.core import MatchConditions

from cfc_dagster_utils.components._azure_publication import Publication
from cfc_dagster_utils.components.azure import AzureBlobInputComponent

DEST = "inputs/local.csv"
KEY = dg.AssetKey(["inputs", "stations"])
NAME = "reference/* literal.csv"
RESOURCE = "azure_blob_storage"
STATE = ".cfc-dagster-utils/azure"
RECORD = Path(STATE) / (hashlib.sha256(DEST.encode()).hexdigest() + ".json")
SIGNED_URL = "https://private.example/file?sig=SECRET"


class Storage:
    def __init__(self, account: str = "first", data: bytes = b"abcdef") -> None:
        self.service = Mock(
            account_name=account,
            url=f"https://{account}.blob.core.windows.net/?sig=SECRET",
        )
        self.client = self.service.get_blob_client.return_value
        self.properties = SimpleNamespace(etag='"v1"', size=len(data))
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
        assert prepared == root / component.destination
        reads.append(prepared.read_bytes())

    result = dg.materialize(
        [_asset(root, component), consumer],
        resources={component.resource_key: storage},
        raise_on_error=False,
    )
    assert result.success != failure
    if failure:
        assert not reads
        assert not result.get_asset_materialization_events()
        assert component.key.to_user_string() in str(result.all_events)
        assert component.destination in str(result.all_events)
    else:
        assert reads == [(root / component.destination).read_bytes()]
    assert storage.opens == storage.closes
    return result


def test_selection_and_zero_length(tmp_path: Path) -> None:
    first, second = Storage(), Storage("second", b"")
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
        resource.service.get_container_client.assert_not_called()
    assert (tmp_path / "empty").read_bytes() == b""


def test_publication(tmp_path: Path) -> None:
    storage = Storage()
    versions = []
    ids = set()
    etags = ('"v1"', '"v1"', '"v2"')
    for etag in etags:
        storage.properties.etag = etag
        result = _run(
            tmp_path, storage, download_policy="always", verification_policy="metadata"
        )
        assert (tmp_path / DEST).read_bytes() == b"abcdef"
        record = json.loads((tmp_path / RECORD).read_bytes())
        ids.add(UUID(record["publication_id"]))
        versions.append(record["input_version"])
        assert record == {
            "schema_version": 1,
            "asset_key": list(KEY.path),
            "account": "first@first.blob.core.windows.net:443",
            "container": "observations",
            "selector_type": "blob",
            "selector": NAME,
            "destination": DEST,
            "publication_id": record["publication_id"],
            "input_version": versions[-1],
            "members": [
                {
                    "name": NAME,
                    "etag": etag,
                    "size_bytes": 6,
                    "mtime_ns": (tmp_path / DEST).stat().st_mtime_ns,
                    "sha256": hashlib.sha256(b"abcdef").hexdigest(),
                }
            ],
        }
        storage.client.download_blob.assert_called_with(
            etag=etag, match_condition=MatchConditions.IfNotModified
        )
        (event,) = [
            e for e in result.get_asset_materialization_events() if e.asset_key == KEY
        ]
        materialization = event.materialization
        assert materialization
        assert materialization.tags
        assert materialization.tags["dagster/data_version"] == versions[-1]
        metadata = {k: v.value for k, v in materialization.metadata.items()}
        assert isinstance(metadata.pop("path"), str)
        for field in (
            "remote_inspection_duration_ms",
            "verification_duration_ms",
            "download_duration_ms",
            "duration_ms",
        ):
            assert isinstance(metadata.pop(field), float)
        assert metadata == {
            "destination": DEST,
            "file_count": 1,
            "size_bytes": 6,
            "downloaded_bytes": 6,
            "downloaded_file_count": 1,
            "reused_file_count": 0,
            "download_policy": "always",
            "verification_policy": "metadata",
        }
        assert "SECRET" not in str(result.all_events) + str(record)
    assert len(ids) == len(etags)
    assert versions[0] == versions[1] != versions[2]
    assert storage.client.download_blob.call_count == len(etags)
    assert list((tmp_path / STATE).iterdir()) == [tmp_path / RECORD]
    assert list((tmp_path / "inputs").iterdir()) == [tmp_path / DEST]


@pytest.mark.parametrize("policy", ["if_changed", "always"])
def test_ownership(tmp_path: Path, policy: str) -> None:
    storage = Storage()
    target = tmp_path / DEST
    record = tmp_path / RECORD
    target.mkdir(parents=True)
    _run(tmp_path, storage, failure=True, download_policy=policy)
    target.rmdir()
    target.write_bytes(b"mine")
    result = _run(tmp_path, storage, failure=True, download_policy=policy)
    assert str(RECORD) in str(result.all_events)
    assert target.read_bytes() == b"mine"
    target.unlink()
    _run(tmp_path, storage)
    original = record.read_bytes()
    for update in (
        {"key": dg.AssetKey("other")},
        {"container": "other"},
        {"blob": "other"},
    ):
        _run(tmp_path, storage, failure=True, download_policy=policy, **update)
    _run(tmp_path, Storage("other"), failure=True, download_policy=policy)
    assert record.read_bytes() == original
    for invalid in (
        b"{",
        b"{}",
        original.replace(DEST.encode(), b"other"),
        original.replace(b"first@first.blob.core.windows.net:443", b"first"),
        original.replace(b"sha256", b"corrupt"),
        original.replace(b'"name": "reference/', b'"name": "other/'),
    ):
        record.write_bytes(invalid)
        _run(tmp_path, storage, failure=True, download_policy=policy)
        assert record.read_bytes() == invalid
    assert storage.client.download_blob.call_count == 1
    assert target.read_bytes() == b"abcdef"


@pytest.mark.parametrize("path", ["inputs", DEST, STATE, str(RECORD)])
@pytest.mark.parametrize("outside", [True, False])
def test_links(tmp_path: Path, path: str, *, outside: bool) -> None:
    root = tmp_path / "project"
    link = root / path
    link.parent.mkdir(parents=True)
    other = (tmp_path if outside else root) / "other"
    if path in (DEST, str(RECORD)):
        other.write_bytes(b"mine")
    else:
        other.mkdir()
    link.symlink_to(other)
    before = set(tmp_path.rglob("*"))
    _run(root, Storage(), failure=True)
    assert set(tmp_path.rglob("*")) == before
    assert link.is_symlink()


def _broken_stream() -> Iterator[bytes]:
    yield b"abc"
    raise OSError(SIGNED_URL)


@pytest.mark.parametrize(
    "fault",
    [
        "denied",
        "missing",
        "condition",
        "interrupted",
        "short",
        "drift",
        "disappeared",
        "io",
    ],
)
def test_failed_transfer(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    _run(tmp_path, Storage(data=b"old"))
    original = (tmp_path / RECORD).read_bytes()
    storage = Storage()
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
    elif fault == "drift":
        properties.side_effect = [
            storage.properties,
            SimpleNamespace(etag="changed", size=6),
        ]
    elif fault == "disappeared":
        properties.side_effect = [storage.properties, FileNotFoundError(SIGNED_URL)]
    else:
        monkeypatch.setattr("shutil.copystat", Mock(side_effect=OSError(SIGNED_URL)))
    result = _run(tmp_path, storage, failure=True)
    assert (tmp_path / RECORD).read_bytes() == original
    assert (tmp_path / DEST).read_bytes() == b"old"
    assert list((tmp_path / STATE).iterdir()) == [tmp_path / RECORD]
    assert list((tmp_path / "inputs").iterdir()) == [tmp_path / DEST]
    output = (
        str(result.all_events)
        + str(capfd.readouterr())
        + caplog.text
        + original.decode()
    )
    assert "SECRET" not in output
    assert "private.example" not in output


def test_independent_projects_and_versions(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    _run(first, Storage())
    _run(second, Storage(data=b"second"))
    assert (first / DEST).read_bytes() == b"abcdef"
    assert (second / DEST).read_bytes() == b"second"
    _run(
        first,
        Storage(),
        destination="alternative",
        download_policy="if_changed",
        verification_policy="checksum",
    )
    records = [json.loads(path.read_bytes()) for path in (first / STATE).iterdir()]
    assert {record["destination"] for record in records} == {DEST, "alternative"}
    assert len({record["input_version"] for record in records}) == 1


def test_commit_failure_retains_previous_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, Storage(data=b"previous bytes"))
    record = tmp_path / RECORD
    original = record.read_bytes()
    replace_path = Path.replace
    pending = record.with_suffix(".pending.json")

    def fail_commit(path: Path, target: Path) -> Path:
        if target == record:
            raise PermissionError(SIGNED_URL)
        return replace_path(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_commit)
        _run(tmp_path, Storage(), failure=True)
    journal = json.loads(pending.read_bytes())
    assert journal["progress"] == "published"
    assert UUID(journal["publication_id"]) != UUID(
        json.loads(original)["publication_id"]
    )
    assert (tmp_path / journal["staging"]).parent == (tmp_path / DEST).parent
    assert journal["destination"] == DEST
    assert record.read_bytes() == original
    assert (tmp_path / journal["previous"]).read_bytes() == b"previous bytes"
    assert (tmp_path / DEST).read_bytes() == b"abcdef"


def test_unreadable_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(tmp_path, Storage())
    read = Path.read_bytes

    def deny_record(path: Path) -> bytes:
        if path == tmp_path / RECORD:
            raise PermissionError(SIGNED_URL)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", deny_record)
    _run(tmp_path, Storage(data=b"unexpected"), failure=True)
    assert (tmp_path / DEST).read_bytes() == b"abcdef"


PENDING = RECORD.with_suffix(".pending.json")


def _interrupt(root: Path, monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    replace_path = Path.replace

    def interrupt(path: Path, target: Path) -> Path:
        if boundary == "prepared" and target == root / DEST:
            raise OSError
        if boundary == "published" and target == root / RECORD:
            raise OSError
        result = replace_path(path, target)
        if (boundary == "promoted" and target == root / DEST) or (
            boundary == "committed" and target == root / RECORD
        ):
            raise OSError
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        _run(root, Storage(), failure=True, download_policy="always")
    assert (root / PENDING).exists()


def _offline(root: Path) -> None:
    offline = Storage()
    offline.client.get_blob_properties.side_effect = PermissionError
    _run(root, offline, failure=True)
    offline.client.get_blob_properties.assert_called_once()
    assert not (root / PENDING).exists()


@pytest.mark.parametrize("boundary", ["prepared", "promoted", "published", "committed"])
@pytest.mark.parametrize("existing", [True, False])
def test_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, *, existing: bool
) -> None:
    record = tmp_path / RECORD
    target = tmp_path / DEST
    if existing:
        _run(tmp_path, Storage(data=b"old"))
    original = record.read_bytes() if existing else None
    _interrupt(tmp_path, monkeypatch, boundary)
    _offline(tmp_path)
    if boundary == "committed":
        assert target.read_bytes() == b"abcdef"
        assert record.read_bytes() != original
    elif existing:
        assert target.read_bytes() == b"old"
        assert record.read_bytes() == original
    else:
        assert not target.exists()
        assert not record.exists()
    assert not list(target.parent.glob(".*"))
    _run(tmp_path, Storage())


@pytest.mark.parametrize("committed", [True, False])
def test_identical_forced_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, committed: bool
) -> None:
    _run(tmp_path, Storage())
    record = tmp_path / RECORD
    target = tmp_path / DEST
    first = json.loads(record.read_bytes())
    _interrupt(tmp_path, monkeypatch, "committed" if committed else "published")
    pending = tmp_path / PENDING
    journal = json.loads(pending.read_bytes())
    previous = tmp_path / journal["previous"]
    expected_inode = (target if committed else previous).stat().st_ino
    assert first["publication_id"] != journal["publication_id"]
    second = json.loads(record.read_bytes())
    assert second["input_version"] == first["input_version"]
    assert (second["publication_id"] == journal["publication_id"]) == committed
    journal["progress"] = "prepared"
    pending.write_text(json.dumps(journal))
    unlink = Path.unlink

    def interrupt(path: Path, *, missing_ok: bool = False) -> None:
        if path == pending:
            raise OSError
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        _run(tmp_path, Storage(), failure=True)
    assert pending.exists()
    _offline(tmp_path)
    assert target.stat().st_ino == expected_inode
    assert json.loads(record.read_bytes()) == second


@pytest.mark.parametrize("moved", [True, False])
def test_interrupted_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, moved: bool
) -> None:
    _run(tmp_path, Storage(data=b"old"))
    target = tmp_path / DEST
    unlink = Path.unlink

    def interrupt(path: Path, *, missing_ok: bool = False) -> None:
        if path.suffix == ".stage":
            raise OSError
        unlink(path, missing_ok=missing_ok)

    if moved:
        _interrupt(tmp_path, monkeypatch, "prepared")
        target.unlink()
    else:
        storage = Storage()
        storage.chunks.side_effect = _broken_stream
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", interrupt)
            _run(tmp_path, storage, failure=True)
    unrelated = target.with_name(".other.stage")
    unrelated.write_bytes(b"mine")
    _offline(tmp_path)
    assert target.read_bytes() == b"old"
    assert unrelated.read_bytes() == b"mine"
    assert set(target.parent.iterdir()) == {target, unrelated}


@pytest.mark.parametrize(
    "fault",
    ["changed", "missing", "escape", "wrong_id", "missing_backup", "missing_record"],
)
def test_ambiguous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    if fault in ("wrong_id", "missing_backup", "missing_record"):
        _run(tmp_path, Storage(data=b"old"))
    _interrupt(tmp_path, monkeypatch, "published")
    pending = tmp_path / PENDING
    journal = json.loads(pending.read_bytes())
    if fault == "changed":
        (tmp_path / DEST).write_bytes(b"mine")
    elif fault == "missing":
        del journal["sha256"]
    elif fault == "escape":
        journal["previous"] = "inputs/../mine"
        (tmp_path / "mine").write_bytes(b"mine")
    elif fault == "wrong_id":
        journal["prior_id"] = None
    elif fault == "missing_record":
        (tmp_path / RECORD).unlink()
    else:
        (tmp_path / journal["previous"]).unlink()
    pending.write_text(json.dumps(journal))

    def files() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = files()
    _run(tmp_path, Storage(), failure=True)
    assert files() == before


@pytest.mark.parametrize(
    "name", ["previous", "staging", DEST, STATE, str(RECORD), str(PENDING), "inputs"]
)
@pytest.mark.parametrize("outside", [True, False])
def test_recovery_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, *, outside: bool
) -> None:
    root = tmp_path / "project"
    _run(root, Storage(data=b"old"))
    _interrupt(root, monkeypatch, "prepared")
    pending = root / PENDING
    journal = json.loads(pending.read_bytes())
    link = root / journal.get(name, name)
    other = (tmp_path if outside else root) / "elsewhere"
    link.rename(other)
    link.symlink_to(other)
    before = set(tmp_path.rglob("*"))
    _run(root, Storage(), failure=True)
    assert set(tmp_path.rglob("*")) == before
    assert link.is_symlink()


@pytest.mark.parametrize("policy", ["always", "if_changed"])
def test_cleanup_and_manual_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    policy: str,
) -> None:
    root = tmp_path / "project"
    _run(root, Storage(data=b"old"))
    unlink = Path.unlink

    def interrupt(path: Path, *, missing_ok: bool = False) -> None:
        if path.suffix == ".previous":
            raise OSError
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        result = _run(root, Storage())
    assert "Cleanup will retry" in capfd.readouterr().err
    (event,) = [
        e for e in result.get_asset_materialization_events() if e.asset_key == KEY
    ]
    journal = json.loads((root / PENDING).read_bytes())
    assert journal["publication_id"] not in str(event)
    target = root / DEST
    record = root / RECORD
    original = record.read_bytes()
    assert target.read_bytes() == b"abcdef"
    new = Storage(data=b"new")
    conflict = _run(root, new, blob="other", download_policy=policy, failure=True)
    assert str(RECORD) in str(conflict.all_events)
    # All consumers have returned. Resolve the original owner's cleanup first.
    _offline(root)
    assert not (root / journal["previous"]).exists()
    saved = target.rename(tmp_path / "saved")
    saved_record = record.rename(tmp_path / "saved.json")
    _run(root, new, blob="other", download_policy=policy)
    assert saved.read_bytes() == b"abcdef"
    assert saved_record.read_bytes() == original
    assert target.read_bytes() == b"new"
    new.client.download_blob.assert_called_once()
    new.client.upload_blob.assert_not_called()
    new.client.delete_blob.assert_not_called()


def test_retry_includes_recovery_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _interrupt(tmp_path, monkeypatch, "published")
    clock = Mock(return_value=0.0)
    monkeypatch.setattr("cfc_dagster_utils.components.azure.perf_counter", clock)
    unlink = Path.unlink

    def recover(path: Path, *, missing_ok: bool = False) -> None:
        unlink(path, missing_ok=missing_ok)
        if path == tmp_path / DEST:
            clock.return_value = 1.0

    monkeypatch.setattr(Path, "unlink", recover)
    storage = Storage(data=b"fresh")
    result = _run(tmp_path, storage)
    (event,) = [
        e for e in result.get_asset_materialization_events() if e.asset_key == KEY
    ]
    assert event.materialization
    duration_ms = 1000
    assert event.materialization.metadata["duration_ms"].value == duration_ms
    inspections = 2
    assert storage.client.get_blob_properties.call_count == inspections
    assert (tmp_path / DEST).read_bytes() == b"fresh"


def test_partial_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(tmp_path, Storage(data=b"original"))
    replace_path = Path.replace

    def stop_after_start(path: Path, target: Path) -> Path:
        result = replace_path(path, target)
        if target == tmp_path / PENDING:
            raise OSError
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop_after_start)
        _run(tmp_path, Storage(), failure=True)
    journal = json.loads((tmp_path / PENDING).read_bytes())
    previous = tmp_path / journal["previous"]
    previous.write_bytes(b"orig")
    _offline(tmp_path)
    assert not previous.exists()
    assert (tmp_path / DEST).read_bytes() == b"original"


@pytest.mark.parametrize("verification", ["checksum", "metadata"])
def test_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verification: str
) -> None:
    _run(tmp_path, Storage())
    record = tmp_path / RECORD
    original = record.read_bytes()
    storage = Storage()
    storage.service.credential = "rotated"
    storage.service.url = "https://FIRST.blob.core.windows.net:443/?sig=rotated"
    staging = Mock(side_effect=AssertionError)
    monkeypatch.setattr(Publication, "staging", staging)
    digest = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", digest)
    with mock_patch.object(
        Path, "open", autospec=True, side_effect=Path.open
    ) as opened:
        result = _run(
            tmp_path, storage, resource_key="alias", verification_policy=verification
        )
    # The consumer and _run's independent comparison each read the target once.
    consumer_reads = 2
    reads = [call for call in opened.call_args_list if call.args[0] == tmp_path / DEST]
    assert len(reads) == consumer_reads + int(verification == "checksum")
    staging.assert_not_called()
    assert digest.call_count == int(verification == "checksum")
    storage.client.download_blob.assert_not_called()
    inspections = 2
    assert storage.client.get_blob_properties.call_count == inspections
    assert record.read_bytes() == original
    (event,) = [
        e for e in result.get_asset_materialization_events() if e.asset_key == KEY
    ]
    materialization = event.materialization
    assert materialization
    assert materialization.tags
    assert (
        materialization.tags["dagster/data_version"]
        == json.loads(original)["input_version"]
    )
    metadata = {k: v.value for k, v in materialization.metadata.items()}
    assert isinstance(metadata.pop("path"), str)
    for field in (
        "remote_inspection_duration_ms",
        "verification_duration_ms",
        "duration_ms",
    ):
        assert isinstance(metadata.pop(field), float)
    assert metadata == {
        "destination": DEST,
        "file_count": 1,
        "size_bytes": 6,
        "downloaded_bytes": 0,
        "downloaded_file_count": 0,
        "reused_file_count": 1,
        "download_policy": "if_changed",
        "verification_policy": verification,
        "download_duration_ms": 0.0,
    }


@pytest.mark.parametrize("change", ["missing", "size", "edit", "etag", "always"])
def test_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    _run(tmp_path, Storage())
    target = tmp_path / DEST
    record = tmp_path / RECORD
    original = json.loads(record.read_bytes())
    storage = Storage()
    if change == "missing":
        target.unlink()
    elif change == "size":
        target.write_bytes(b"short")
    elif change == "edit":
        target.write_bytes(b"edited")
        os.utime(target, ns=(0, 0))
    elif change == "etag":
        storage.properties.etag = '"v2"'
    digest = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", digest)
    options = {"download_policy": "always"} if change == "always" else {}
    _run(tmp_path, storage, **options)
    assert digest.call_count == int(change == "edit")
    storage.client.download_blob.assert_called_once_with(
        etag=storage.properties.etag, match_condition=MatchConditions.IfNotModified
    )
    assert target.read_bytes() == b"abcdef"
    updated = json.loads(record.read_bytes())
    assert updated["publication_id"] != original["publication_id"]
    assert (updated["input_version"] == original["input_version"]) == (change != "etag")


def test_preserved_timestamp_edit(tmp_path: Path) -> None:
    _run(tmp_path, Storage(), verification_policy="metadata")
    target = tmp_path / DEST
    record = tmp_path / RECORD
    original = record.read_bytes()
    timestamp = target.stat().st_mtime_ns
    target.write_bytes(b"edited")
    os.utime(target, ns=(timestamp, timestamp))
    storage = Storage()
    _run(tmp_path, storage, verification_policy="metadata")
    storage.client.download_blob.assert_not_called()
    assert target.read_bytes() == b"edited"
    assert record.read_bytes() == original
    _run(tmp_path, storage)
    storage.client.download_blob.assert_called_once()
    assert target.read_bytes() == b"abcdef"
    assert (
        json.loads(record.read_bytes())["input_version"]
        == json.loads(original)["input_version"]
    )


@pytest.mark.parametrize("repair", [False, True])
@pytest.mark.parametrize("outcome", ["success", "drift", "offline"])
def test_metadata_fallback(tmp_path: Path, outcome: str, *, repair: bool) -> None:
    _run(tmp_path, Storage())
    record = tmp_path / RECORD
    original = record.read_bytes()
    target = tmp_path / DEST
    if repair:
        target.write_bytes(b"edited")
    os.utime(target, ns=(0, 0))
    storage = Storage()
    if outcome != "success":
        final = (
            PermissionError()
            if outcome == "offline"
            else SimpleNamespace(etag="changed", size=6)
        )
        storage.client.get_blob_properties.side_effect = [storage.properties, final]
    _run(
        tmp_path, storage, verification_policy="metadata", failure=outcome != "success"
    )
    assert storage.client.download_blob.call_count == int(repair)
    if outcome != "success":
        assert record.read_bytes() == original
        assert target.read_bytes() == (b"edited" if repair else b"abcdef")
        assert target.stat().st_mtime_ns == 0
        assert not (tmp_path / PENDING).exists()
    else:
        assert target.read_bytes() == b"abcdef"
        if not repair:
            expected = json.loads(original)
            expected["members"][0]["mtime_ns"] = 0
            assert json.loads(record.read_bytes()) == expected


@pytest.mark.parametrize("policy", ["if_changed", "always"])
def test_offline_owned_copy(tmp_path: Path, policy: str) -> None:
    _run(tmp_path, Storage())
    original = (tmp_path / RECORD).read_bytes()
    storage = Storage()
    storage.client.get_blob_properties.side_effect = PermissionError
    _run(tmp_path, storage, download_policy=policy, failure=True)
    storage.client.get_blob_properties.assert_called_once()
    storage.client.download_blob.assert_not_called()
    assert (tmp_path / RECORD).read_bytes() == original
    assert (tmp_path / DEST).read_bytes() == b"abcdef"


@pytest.mark.parametrize("policy", ["if_changed", "always"])
def test_unresolved_transaction_blocks_owned_copy(tmp_path: Path, policy: str) -> None:
    _run(tmp_path, Storage())
    original = (tmp_path / RECORD).read_bytes()
    pending = tmp_path / PENDING
    pending.write_bytes(b"{}")
    storage = Storage()
    _run(tmp_path, storage, download_policy=policy, failure=True)
    storage.client.download_blob.assert_not_called()
    assert pending.read_bytes() == b"{}"
    assert (tmp_path / RECORD).read_bytes() == original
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


@pytest.mark.parametrize("policy", ["if_changed", "always"])
def test_endpoint_ownership(tmp_path: Path, policy: str) -> None:
    _run(tmp_path, Storage())
    original = (tmp_path / RECORD).read_bytes()
    other = Storage(data=b"second")
    other.service.url = "https://first.blob.core.usgovcloudapi.net/?sig=SECRET"
    _run(tmp_path, other, failure=True, download_policy=policy)
    other.client.get_blob_properties.assert_not_called()
    assert (tmp_path / DEST).read_bytes() == b"abcdef"
    assert (tmp_path / RECORD).read_bytes() == original
    _run(tmp_path / "other", other)
    assert (
        json.loads((tmp_path / "other" / RECORD).read_bytes())["input_version"]
        != json.loads(original)["input_version"]
    )


def test_modified_backup_blocks_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, Storage(data=b"before"))
    _interrupt(tmp_path, monkeypatch, "published")
    pending = tmp_path / PENDING
    journal = pending.read_bytes()
    backup = tmp_path / json.loads(journal)["previous"]
    timestamp = backup.stat().st_mtime_ns
    backup.write_bytes(b"edited")
    os.utime(backup, ns=(timestamp, timestamp))
    storage = Storage()
    _run(tmp_path, storage, failure=True, verification_policy="metadata")
    storage.client.get_blob_properties.assert_not_called()
    assert pending.read_bytes() == journal
    assert backup.read_bytes() == b"edited"
    assert (tmp_path / DEST).read_bytes() == b"abcdef"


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
    original = (tmp_path / RECORD).read_bytes()
    assert (tmp_path / DEST).read_bytes() == b"abcdef"
    _run(tmp_path, storage)
    storage.client.download_blob.assert_called_once()
    assert (tmp_path / RECORD).read_bytes() == original
