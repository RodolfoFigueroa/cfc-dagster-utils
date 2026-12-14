import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import dagster as dg
import pytest
from azure.core import MatchConditions

from cfc_dagster_utils.components._azure_publication import Publication
from tests.test_azure import _sample_tree
from tests.test_azure_publication import (
    KEY,
    RESOURCE,
    Storage,
    _asset,
    _broken_stream,
    _component,
)

PREFIX = "incoming/readings/"
SECOND_LISTING = 2
DEST = "inputs/readings"
NESTED = PREFIX + "estación A/ data.csv"
FILES = {NESTED: b"abcdef", "zero": b""}


class PrefixStorage(Storage):
    def __init__(self, files: dict[str, bytes]) -> None:
        super().__init__()
        self.files = files
        self.pages = 0
        self.etag = "v1"
        self.etags: dict[str, str] = {}
        self.downloads: list[str] = []
        self.listing = self.service.get_container_client.return_value.list_blobs
        self.listing.side_effect = self.list_blobs
        self.service.get_blob_client.side_effect = self.get_blob

    def list_blobs(self, *, name_starts_with: str) -> Iterator[SimpleNamespace]:
        assert name_starts_with == PREFIX
        items = [
            SimpleNamespace(
                name=PREFIX + name, size=len(data), etag=self.etags.get(name, self.etag)
            )
            for name, data in self.files.items()
        ]
        items.append(SimpleNamespace(name="incoming/readings-old/x", size=1, etag="v"))
        if self.listing.call_count % 2 == 0:
            items.reverse()
        for item in items:
            if item.name.startswith(name_starts_with):
                self.pages += 1
                yield item

    def get_blob(self, *, container: str, blob: str) -> Mock:
        assert container == "observations"
        if blob == "reference/stations-current.csv":
            return self.client
        name = blob.removeprefix(PREFIX)
        client = Mock()

        def download(*, etag: str, match_condition: MatchConditions) -> Mock:
            assert etag == self.etags.get(name, self.etag)
            assert match_condition == MatchConditions.IfNotModified
            self.downloads.append(name)
            data = self.files[name]
            return Mock(chunks=Mock(return_value=[data[:1], data[1:]]))

        client.download_blob.side_effect = download
        return client


def _contents(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


def _run(
    root: Path,
    storage: PrefixStorage,
    *,
    failure: bool = False,
    policy: str = "always",
    verification: str = "checksum",
) -> dg.ExecuteInProcessResult:
    component = _component(
        blob=None,
        prefix=PREFIX,
        destination=DEST,
        download_policy=policy,
        verification_policy=verification,
    )
    reads = []

    @dg.asset(ins={"prepared": dg.AssetIn(key=KEY)})
    def consumer(prepared: Path) -> None:
        assert prepared == root / DEST
        reads.append(_contents(prepared))

    result = dg.materialize(
        [_asset(root, component), consumer],
        resources={RESOURCE: storage},
        raise_on_error=False,
    )
    assert result.success != failure
    if failure:
        assert not reads
        assert not result.get_asset_materialization_events()
    else:
        assert reads == [
            {k: v for k, v in storage.files.items() if k and not k.endswith("/")}
        ]
    return result


def test_prefix(tmp_path: Path) -> None:
    publication = Publication(tmp_path, DEST)
    publication.target.mkdir(parents=True)
    storage = PrefixStorage(FILES | {"": b"", "nested/": b""})
    versions = []
    for _ in range(2):
        result = _run(tmp_path, storage)
        (event,) = [
            e for e in result.get_asset_materialization_events() if e.asset_key == KEY
        ]
        materialization = event.materialization
        assert materialization
        assert materialization.tags
        record = json.loads(publication.record.read_bytes())
        versions.append(record["input_version"])
        assert materialization.tags["dagster/data_version"] == versions[-1]
        assert record["selector_type"] == "prefix"
        assert record["members"] == [
            {
                "name": PREFIX + name,
                "etag": "v1",
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "mtime_ns": (publication.target / name).stat().st_mtime_ns,
            }
            for name, data in FILES.items()
        ]
        metadata = {k: v.value for k, v in materialization.metadata.items()}
        assert isinstance(metadata.pop("path"), str)
        for field in ("remote_inspection", "verification", "download", ""):
            assert isinstance(
                metadata.pop(f"{field + '_' if field else ''}duration_ms"), float
            )
        assert metadata == {
            "destination": DEST,
            "file_count": 2,
            "size_bytes": 6,
            "downloaded_bytes": 6,
            "downloaded_file_count": 2,
            "reused_file_count": 0,
            "download_policy": "always",
            "verification_policy": "checksum",
        }
    assert versions[0] == versions[1]
    assert storage.downloads == list(FILES) * 2
    assert storage.pages == len(storage.files) * 4
    for files in (FILES, FILES | {"a": b""}, FILES | {"b": b""}, {"b": b""}):
        storage.etag = "v2"
        storage.files = files
        _run(tmp_path, storage)
        version = json.loads(publication.record.read_bytes())["input_version"]
        assert version not in versions
        versions.append(version)


@pytest.mark.parametrize(
    "name",
    [
        "/abs",
        "C:foo",
        "a/D:/x",
        "a\\b",
        "a//b",
        "a/./b",
        "../other",
        "a/../b",
        "a/b",
        "marker/",
    ],
)
def test_bad_later_page(tmp_path: Path, name: str) -> None:
    other = tmp_path / "other"
    other.write_bytes(b"keep")
    storage = PrefixStorage({"a": b"a", name: b"bad"})
    _run(tmp_path, storage, failure=True)
    assert not storage.downloads
    assert _contents(tmp_path) == {"other": b"keep"}
    assert list(tmp_path.iterdir()) == [other]


@pytest.mark.parametrize("name", ["a", "A", "A/b"])
def test_collision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(
        "cfc_dagster_utils.components._azure_publication.case_sensitive",
        lambda _: False,
    )
    storage = PrefixStorage({})
    storage.listing.side_effect = [
        iter(SimpleNamespace(name=PREFIX + n, size=1, etag="v") for n in ("a", name))
    ]
    _run(tmp_path, storage, failure=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("policy", ["always", "if_changed"])
def test_ownership(tmp_path: Path, policy: str) -> None:
    target = tmp_path / DEST
    target.parent.mkdir()
    storage = PrefixStorage(FILES)
    target.write_bytes(b"keep")
    _run(tmp_path, storage, failure=True, policy=policy)
    assert target.read_bytes() == b"keep"
    target.unlink()
    target.mkdir()
    notes = target / "notes"
    notes.touch()
    _run(tmp_path, storage, failure=True, policy=policy)
    notes.unlink()
    _run(tmp_path, storage, policy=policy)
    storage.service.account_name = "another"
    _run(tmp_path, storage, failure=True, policy=policy)
    storage.service.account_name = "first"
    notes = (target / NESTED).with_name("notes")
    notes.write_bytes(b"keep")
    storage.files = {"new": b"new"}
    _run(tmp_path, storage, failure=True, policy=policy)
    assert notes.read_bytes() == b"keep"
    notes.unlink()
    notes.symlink_to(target / "zero")
    _run(tmp_path, storage, failure=True, policy=policy)
    assert notes.is_symlink()
    notes.unlink()
    assert _contents(target) == FILES


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "markers",
        "etag",
        "added",
        "removed",
        "page",
        "condition",
        "missing",
        "short",
        "stream",
        "io",
    ],
)
def test_failed_refresh(
    tmp_path: Path, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, PrefixStorage(FILES))
    storage = PrefixStorage({"a": b"new", "b": b"data"})
    initial = list(storage.list_blobs(name_starts_with=PREFIX))
    if fault in {"empty", "markers"}:
        storage.files = {} if fault == "empty" else {"folder/": b""}
    elif fault in {"etag", "added", "removed", "page"}:

        def second() -> Iterator[SimpleNamespace]:
            yield initial[0]
            if fault == "page":
                raise OSError
            if fault == "etag":
                initial[1].etag = "v2"
            if fault != "removed":
                yield initial[1]
            if fault == "added":
                yield SimpleNamespace(name=PREFIX + "c", etag="v1", size=3)

        storage.listing.side_effect = [iter(initial), second()]
    elif fault == "io":
        monkeypatch.setattr(
            "cfc_dagster_utils.components.azure._download",
            Mock(side_effect=PermissionError),
        )
    else:
        storage.service.get_blob_client.side_effect = None
        if fault in {"condition", "missing"}:
            storage.client.download_blob.side_effect = (
                ValueError if fault == "condition" else FileNotFoundError
            )
        else:
            storage.chunks.return_value = (
                _broken_stream() if fault == "stream" else [b"x"]
            )
    _run(tmp_path, storage, failure=True)
    assert _contents(tmp_path / DEST) == FILES
    assert list((tmp_path / DEST).parent.iterdir()) == [tmp_path / DEST]
    assert not Publication(tmp_path, DEST).pending.exists()


def _interrupt(
    root: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> Publication:
    publication = Publication(root, DEST)
    replace = Path.replace

    def stop(path: Path, target: Path) -> Path:
        if boundary == "promotion_error" and path.suffix == ".stage":
            raise OSError
        result = replace(path, target)
        if (
            (boundary == "moved" and target.suffix == ".previous")
            or (boundary == "promoted" and target == publication.target)
            or (boundary == "committed" and target == publication.record)
        ):
            raise OSError
        return result

    storage = PrefixStorage({"updated/file": b"new"})
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop)
        if boundary == "staging":
            storage.listing.side_effect = [
                storage.list_blobs(name_starts_with=PREFIX),
                OSError,
            ]
            patch.setattr(
                "cfc_dagster_utils.components._azure_publication.shutil",
                Mock(rmtree=Mock(side_effect=OSError)),
            )
        _run(root, storage, failure=True)
    assert publication.pending.exists()
    return publication


def _offline(root: Path) -> None:
    storage = PrefixStorage({})
    storage.listing.side_effect = OSError
    _run(root, storage, failure=True)
    storage.listing.assert_called_once_with(name_starts_with=PREFIX)


@pytest.mark.parametrize(
    ("initial", "boundary"),
    [
        (initial, boundary)
        for initial in ("absent", "empty", "owned")
        for boundary in ("staging", "moved", "promotion_error", "promoted", "committed")
        if initial != "absent" or boundary != "moved"
    ],
)
def test_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, initial: str
) -> None:
    if initial == "owned":
        _run(tmp_path, PrefixStorage(FILES))
    if initial == "empty":
        (tmp_path / DEST).mkdir(parents=True)
    publication = _interrupt(tmp_path, monkeypatch, boundary)
    if boundary == "promotion_error":
        assert publication.target.exists() == (initial != "absent")
    if boundary == "moved":
        assert not publication.target.exists()
    _offline(tmp_path)
    assert not publication.pending.exists()
    if boundary == "committed":
        assert _contents(publication.target) == {"updated/file": b"new"}
    elif initial == "owned":
        assert _contents(publication.target) == FILES
    else:
        assert publication.target.exists() == (initial == "empty")
        assert not publication.record.exists()
    _run(tmp_path, PrefixStorage(FILES))
    assert list(publication.target.parent.iterdir()) == [publication.target]


@pytest.mark.parametrize("fault", ["extra", "link", "backup", "digest", "journal"])
def test_ambiguous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    _run(tmp_path, PrefixStorage(FILES))
    publication = _interrupt(tmp_path, monkeypatch, "promoted")
    tx = json.loads(publication.pending.read_bytes())
    backup = tmp_path / tx["previous"]
    if fault == "extra":
        (backup / "notes").write_bytes(b"keep")
    elif fault == "link":
        (publication.target / "updated/link").symlink_to(backup)
    elif fault == "backup":
        backup.rename(tmp_path / "other")
    elif fault == "journal":
        tx["previous"] = DEST
        publication.pending.write_text(json.dumps(tx))
    else:
        path = publication.target / "updated/file"
        path.write_bytes(b"bad")
    before = _contents(tmp_path)
    _run(tmp_path, PrefixStorage(FILES), failure=True)
    assert _contents(tmp_path) == before
    assert publication.pending.exists()


def test_interrupted_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(tmp_path, PrefixStorage(FILES))
    publication = _interrupt(tmp_path, monkeypatch, "promoted")
    replace = Path.replace

    def stop(path: Path, target: Path) -> Path:
        if path.suffix == ".previous":
            raise OSError
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop)
        _run(tmp_path, PrefixStorage(FILES), failure=True)
    assert not publication.target.exists()
    _offline(tmp_path)
    assert _contents(publication.target) == FILES


def test_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, PrefixStorage(FILES))
    publication = Publication(tmp_path, DEST)
    old = json.loads(publication.record.read_bytes())

    def stop(path: Path) -> None:
        (path / "zero").unlink()
        raise OSError

    with monkeypatch.context() as patch:
        patch.setattr(
            "cfc_dagster_utils.components._azure_publication.shutil", Mock(rmtree=stop)
        )
        _run(tmp_path, PrefixStorage(FILES))
    assert "Cleanup will retry" in capfd.readouterr().err
    tx = json.loads(publication.pending.read_bytes())
    assert tx["publication_id"] != old["publication_id"]
    _offline(tmp_path)
    assert not publication.pending.exists()
    assert not (tmp_path / tx["previous"]).exists()
    assert (
        json.loads(publication.record.read_bytes())["publication_id"]
        == tx["publication_id"]
    )


@pytest.mark.parametrize(
    "location", ["parent", "destination", "nested", "backup", "stage"]
)
def test_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    _run(tmp_path, PrefixStorage(FILES))
    root = tmp_path / DEST
    if location in {"backup", "stage"}:
        publication = _interrupt(tmp_path, monkeypatch, "moved")
        tx = json.loads(publication.pending.read_bytes())
        path = tmp_path / tx["previous" if location == "backup" else "staging"]
        path = path / ("updated" if location == "stage" else "incoming")
    else:
        path = {
            "parent": root.parent,
            "destination": root,
            "nested": root / "incoming",
        }[location]
    moved = tmp_path / "moved"
    path.rename(moved)
    path.symlink_to(moved)
    before = _contents(moved)
    _run(tmp_path, PrefixStorage(FILES), failure=True)
    assert path.is_symlink()
    assert _contents(moved) == before


def _refresh(
    root: Path,
    storage: PrefixStorage,
    expected: list[str],
    verification: str = "checksum",
) -> dict:
    storage.downloads.clear()
    pages = storage.pages
    result = _run(root, storage, policy="if_changed", verification=verification)
    assert storage.pages - pages == 2 * len(storage.files)
    assert storage.downloads == sorted(expected)
    record = json.loads(Publication(root, DEST).record.read_bytes())
    (event,) = [
        e for e in result.get_asset_materialization_events() if e.asset_key == KEY
    ]
    materialization = event.materialization
    assert materialization
    assert materialization.tags
    assert materialization.tags["dagster/data_version"] == record["input_version"]
    metadata = {k: v.value for k, v in materialization.metadata.items()}
    assert isinstance(metadata.pop("path"), str)
    for field in ("remote_inspection_", "verification_", "download_", ""):
        assert isinstance(metadata.pop(f"{field}duration_ms"), float)
    assert metadata == {
        "destination": DEST,
        "file_count": len(storage.files),
        "size_bytes": sum(map(len, storage.files.values())),
        "downloaded_bytes": sum(len(storage.files[name]) for name in expected),
        "downloaded_file_count": len(expected),
        "reused_file_count": len(storage.files) - len(expected),
        "download_policy": "if_changed",
        "verification_policy": verification,
    }
    return record


def test_selective_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = PrefixStorage(FILES | {"change": b"0123456789"})
    original = _refresh(tmp_path, storage, list(storage.files))
    storage.files["change"] = b"abcdefghij"
    storage.etags["change"] = "v2"
    partial = _refresh(tmp_path, storage, ["change"])
    assert partial["input_version"] != original["input_version"]
    assert partial["publication_id"] != original["publication_id"]
    with monkeypatch.context() as patch:
        patch.setattr(
            "cfc_dagster_utils.components.azure.TreePublication.stage_tree",
            Mock(side_effect=AssertionError),
        )
        assert _refresh(tmp_path, storage, []) == partial
    target = tmp_path / DEST
    (target / "zero").unlink()
    (target / "change").write_bytes(b"short")
    member = target / NESTED
    timestamp = member.stat().st_mtime_ns
    member.write_bytes(b"edited")
    os.utime(member, ns=(timestamp, timestamp))
    _refresh(tmp_path, storage, list(storage.files))
    storage.files["new"] = b"added"
    _refresh(tmp_path, storage, ["new"])


def test_metadata_copy(tmp_path: Path) -> None:
    storage = PrefixStorage(FILES | {"change": b"old"})
    original = _refresh(tmp_path, storage, list(storage.files), "metadata")
    member = tmp_path / DEST / NESTED
    timestamp = member.stat().st_mtime_ns
    member.write_bytes(b"edited")
    os.utime(member, ns=(timestamp, timestamp))
    # An unchanged listing permits metadata-only reuse despite the hidden edit.
    storage.downloads.clear()
    assert dg.materialize(
        [
            _asset(
                tmp_path,
                _component(
                    blob=None,
                    prefix=PREFIX,
                    destination=DEST,
                    verification_policy="metadata",
                ),
            )
        ],
        resources={RESOURCE: storage},
    ).success
    assert not storage.downloads
    assert member.read_bytes() == b"edited"
    assert json.loads(Publication(tmp_path, DEST).record.read_bytes()) == original
    storage.files["change"] = b"new"
    storage.etags["change"] = "v2"
    partial = _refresh(tmp_path, storage, [NESTED, "change"], "metadata")
    assert [m["sha256"] for m in partial["members"][1:]] == [
        m["sha256"] for m in original["members"][1:]
    ]
    assert _refresh(tmp_path, storage, []) == partial


@pytest.mark.parametrize("fault", ["page", "etag", "membership"])
@pytest.mark.parametrize("stage", [False, True])
def test_reinspection(tmp_path: Path, fault: str, *, stage: bool) -> None:
    storage = PrefixStorage(dict(FILES))
    original = _refresh(tmp_path, storage, list(FILES))
    publication = Publication(tmp_path, DEST)
    member = publication.target / NESTED
    timestamp = member.stat().st_mtime_ns + 2_000_000_000
    os.utime(member, ns=(timestamp, timestamp))
    if stage:
        storage.files["added"] = b"new"
    storage.listing.reset_mock()
    listing = storage.list_blobs

    def drift(*, name_starts_with: str) -> Iterator[SimpleNamespace]:
        if storage.listing.call_count == SECOND_LISTING:
            if fault == "page":
                raise OSError
            if fault == "etag":
                storage.etags[NESTED] = "changed"
            else:
                del storage.files["zero"]
        yield from listing(name_starts_with=name_starts_with)

    storage.listing.side_effect = drift
    storage.downloads.clear()
    _run(tmp_path, storage, policy="if_changed", verification="metadata", failure=True)
    assert storage.listing.call_count == SECOND_LISTING
    assert storage.downloads == (["added"] if stage else [])
    assert json.loads(publication.record.read_bytes()) == original
    assert _contents(publication.target) == FILES
    if not stage:
        refreshed = _refresh(tmp_path, PrefixStorage(FILES), [], "metadata")
        assert refreshed["members"][0]["mtime_ns"] == member.stat().st_mtime_ns
        assert refreshed["publication_id"] == original["publication_id"]
        member.write_bytes(b"edited")
        _refresh(tmp_path, PrefixStorage(FILES), [NESTED], "metadata")


def test_deletion_and_repair(tmp_path: Path) -> None:
    storage = PrefixStorage(dict(FILES))
    first = _refresh(tmp_path, storage, list(FILES))
    del storage.files["zero"]
    second = _refresh(tmp_path, storage, [])
    assert first["publication_id"] != second["publication_id"]
    assert first["input_version"] != second["input_version"]
    storage.files.clear()
    _run(tmp_path, storage, policy="if_changed", failure=True)
    target = tmp_path / DEST
    assert _contents(target) == {NESTED: FILES[NESTED]}
    storage.files = dict(FILES)
    _refresh(tmp_path, storage, ["zero"])
    del storage.files["zero"]
    (target / NESTED).write_bytes(b"damaged")
    notes = target / "notes"
    notes.write_bytes(b"keep")
    storage.downloads.clear()
    _run(tmp_path, storage, policy="if_changed", failure=True)
    assert not storage.downloads
    assert _contents(target) == {NESTED: b"damaged", "zero": b"", "notes": b"keep"}
    notes.unlink()
    _refresh(tmp_path, storage, [NESTED])


def test_independent_stage(tmp_path: Path) -> None:
    storage = PrefixStorage(dict(FILES))
    _refresh(tmp_path, storage, list(FILES))
    storage.files["new"] = b"added"
    target = tmp_path / DEST
    observed = []
    storage.listing.reset_mock()

    def interrupt(*, name_starts_with: str) -> Iterator[SimpleNamespace]:
        if storage.listing.call_count == SECOND_LISTING:
            (stage,) = [p for p in target.parent.iterdir() if p != target]
            (stage / NESTED).write_bytes(b"edited")
            observed.append((target / NESTED).read_bytes())
            raise OSError
        yield from storage.list_blobs(name_starts_with=name_starts_with)

    storage.listing.side_effect = interrupt
    _run(tmp_path, storage, policy="if_changed", failure=True)
    assert observed == [FILES[NESTED]]
    assert _contents(target) == FILES


def test_sample_consumption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    readings = dg.AssetKey(["inputs", "readings"])
    storage = PrefixStorage({"2025/01.csv": b"original"})
    reads = []

    @dg.asset(
        ins={
            "stations": dg.AssetIn(key_prefix="inputs"),
            "readings": dg.AssetIn(key_prefix="inputs"),
        }
    )
    def reader(stations: Path, readings: Path) -> None:
        reads.append((stations.read_bytes(), _contents(readings)))

    def execute(root: Path, *, single: bool = False) -> bool:
        root.mkdir()
        defs = _sample_tree(
            root, monkeypatch, RESOURCE, include_resource=False
        ).build_defs()

        assets = [
            asset
            for asset in defs.assets or []
            if isinstance(asset, dg.AssetsDefinition)
        ]
        return dg.materialize(
            [*assets, reader],
            resources={RESOURCE: storage},
            selection=[readings] if single else None,
            raise_on_error=False,
        ).success

    first = tmp_path / "selected"
    assert execute(first, single=True)
    assert storage.downloads == ["2025/01.csv"]
    storage.client.get_blob_properties.assert_not_called()
    storage.client.download_blob.assert_not_called()
    assert not reads
    storage.files = {"2026/01.csv": b"new"}
    assert execute(tmp_path / "both")
    assert reads == [(b"abcdef", storage.files)]
    assert _contents(first / DEST) == {"2025/01.csv": b"original"}
    storage.client.get_blob_properties.side_effect = OSError
    assert not execute(tmp_path / "missing_file")
    storage.client.get_blob_properties.side_effect = None
    storage.listing.side_effect = OSError
    assert not execute(tmp_path / "missing_prefix")
    assert reads == [(b"abcdef", storage.files)]


def test_prefix_endpoint_ownership(tmp_path: Path) -> None:
    _refresh(tmp_path, PrefixStorage(FILES), list(FILES))
    other = PrefixStorage(FILES | {NESTED: b"second"})
    other.service.url = "https://first.blob.core.usgovcloudapi.net/"
    _run(tmp_path, other, failure=True, policy="if_changed")
    other.listing.assert_not_called()
    assert _contents(tmp_path / DEST) == FILES
