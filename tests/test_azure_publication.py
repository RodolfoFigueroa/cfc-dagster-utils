import gzip
import hashlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from azure.core import MatchConditions
from azure.core.exceptions import (
    ClientAuthenticationError,
    ResourceModifiedError,
    ResourceNotFoundError,
    ServiceRequestError,
)
from dagster_azure.blob import AzureBlobStorageResource
from dagster_azure.blob.resources import AzureBlobStorageAnonymousCredential

from cfc_dagster_utils.exceptions import FileIntegrityError
from cfc_dagster_utils.storage._publication import Publication
from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource

NAME = "reference/* literal.csv"
URL = "https://first.invalid/?sig=SECRET"
SERVICE_ERROR = "https://private.example/file?sig=SECRET Authorization: Bearer token"
DATA = b"abcdef"
_PRIVATE_MODE = 0o600


def _settings(data: bytes) -> SimpleNamespace:
    return SimpleNamespace(
        content_md5=hashlib.md5(data, usedforsecurity=False).digest()
    )


def _storage(
    cache: Path | None,
    *,
    url: str = URL,
    container: str = "observations",
    prefix: str | None = None,
) -> AzureBlobFileStorageResource:
    return AzureBlobFileStorageResource(
        blob_storage_resource=AzureBlobStorageResource(
            account_url=url, credential=AzureBlobStorageAnonymousCredential()
        ),
        container=container,
        blob_prefix=prefix,
        cache_directory=cache,
    )


def _set_data(blob: Mock, data: bytes) -> None:
    blob.get_blob_properties.return_value = SimpleNamespace(
        etag='"v1"', size=len(data), content_settings=_settings(data)
    )
    blob.download_blob.return_value.chunks.return_value = (
        [data[:3], data[3:]] if data else []
    )


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    factory = Mock()
    monkeypatch.setattr("dagster_azure.blob.resources.BlobServiceClient", factory)
    service = factory.return_value
    yield service
    assert service.get_blob_client.call_count == factory.call_count
    assert service.close.call_count == factory.call_count
    assert service.get_blob_client.return_value.close.call_count == factory.call_count


@pytest.fixture
def blob(service: Mock) -> Mock:
    client = service.get_blob_client.return_value
    _set_data(client, DATA)
    return client


@pytest.fixture
def target(tmp_path: Path, blob: Mock) -> Path:
    path = _storage(tmp_path / "cache").download_to_cache(NAME)
    blob.get_blob_properties.reset_mock()
    blob.download_blob.reset_mock()
    return path


@pytest.mark.usefixtures("blob")
def test_default_cache_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "user-cache"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user-cache"))
    default = _storage(None).download_to_cache(NAME)
    assert default.is_relative_to(tmp_path)
    assert "cfc-dagster-utils" in default.parts
    other = _storage(tmp_path / "override").download_to_cache(NAME)
    assert other.is_relative_to(tmp_path / "override")
    assert default.read_bytes() == other.read_bytes() == DATA


@pytest.mark.parametrize("data", [b"", DATA, gzip.compress(DATA)])
def test_download_preserves_stored_bytes(
    tmp_path: Path, service: Mock, blob: Mock, data: bytes
) -> None:
    _set_data(blob, data)
    settings = blob.get_blob_properties.return_value.content_settings
    settings.content_md5 = bytearray(settings.content_md5)
    if data.startswith(b"\x1f\x8b"):
        settings.content_encoding = "gzip"
    path = _storage(tmp_path, prefix="root/").download_to_cache(NAME)
    service.get_blob_client.assert_called_once_with(
        container="observations", blob=f"root/{NAME}"
    )
    assert blob.method_calls == [
        call.get_blob_properties(),
        call.download_blob(
            etag='"v1"', match_condition=MatchConditions.IfNotModified, decompress=False
        ),
        call.get_blob_properties(),
        call.close(),
    ]
    assert path.is_absolute()
    assert path.name == Path(NAME).name
    assert stat.S_IMODE(path.stat().st_mode) == _PRIVATE_MODE
    assert path.read_bytes() == data
    assert list(tmp_path.iterdir()) == [path.parent]
    assert list(path.parent.iterdir()) == [path]


def test_distinct_cache_entries(tmp_path: Path, blob: Mock) -> None:
    store = _storage(tmp_path)
    versions = [
        store.download_to_cache(NAME),
        _storage(tmp_path, url="https://other.invalid").download_to_cache(NAME),
        _storage(tmp_path, url="https://first.invalid:1234").download_to_cache(NAME),
        _storage(tmp_path, container="other").download_to_cache(NAME),
        _storage(tmp_path, prefix="other").download_to_cache(NAME),
        store.download_to_cache("other/* literal.csv"),
    ]
    _set_data(blob, b"edited")
    latest = store.download_to_cache(NAME)
    assert latest.read_bytes() == b"edited"
    assert len(set(versions)) == len(versions)
    assert all(path.read_bytes() == DATA for path in versions)
    paths = {*versions, latest}
    assert {path.name for path in paths} == {Path(NAME).name}
    assert set(tmp_path.iterdir()) == {path.parent for path in paths}
    assert set(tmp_path.glob("*/*")) == paths
    assert all("SECRET" not in str(path) for path in paths)


@pytest.mark.parametrize(
    "name",
    ["../file", "/file", "C:file", "a/C:file", "a/..", "a/.", "a/", r"a/..\other", URL],
)
def test_invalid_name_before_acquisition(
    tmp_path: Path, service: Mock, name: str
) -> None:
    with pytest.raises(ValueError, match="relative") as caught:
        _storage(tmp_path).download_to_cache(name)
    assert "SECRET" not in str(caught.value)
    service.get_blob_client.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_hit_after_etag_and_sas_change(
    target: Path, blob: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _storage(target.parents[1], url="https://FIRST.invalid:443/?sig=rotated")
    blob.get_blob_properties.return_value.etag = '"v2"'
    forbidden = Mock(side_effect=AssertionError("Unexpected staging"))
    monkeypatch.setattr(Publication, "staging_path", forbidden)
    digest = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", digest)
    before = target.stat()
    assert store.download_to_cache(NAME) == target
    assert target.stat().st_ino == before.st_ino
    assert target.stat().st_mtime_ns == before.st_mtime_ns
    assert blob.get_blob_properties.call_args_list == [call(), call()]
    digest.assert_called_once()
    forbidden.assert_not_called()
    blob.download_blob.assert_not_called()


@pytest.mark.parametrize("local", [None, b"short", b"edited"])
def test_reacquire_missing_or_edited_file(
    target: Path, blob: Mock, local: bytes | None
) -> None:
    if local is None:
        target.unlink()
    else:
        timestamp = target.stat().st_mtime_ns
        target.write_bytes(local)
        os.utime(target, ns=(timestamp, timestamp))
    assert _storage(target.parents[1]).download_to_cache(NAME) == target
    assert target.read_bytes() == DATA
    blob.download_blob.assert_called_once()
    blob.upload_blob.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("etag", ""),
        ("etag", None),
        ("etag", "*"),
        ("etag", "   "),
        ("etag", '"v1"\n'),
        ("etag", b"v1"),
        ("size", None),
        ("size", -1),
        ("size", 6.0),
        ("size", True),
        ("content_settings", None),
        ("content_settings", SimpleNamespace()),
        ("content_settings", SimpleNamespace(content_md5=None)),
        ("content_settings", SimpleNamespace(content_md5="1234567890123456")),
        ("content_settings", SimpleNamespace(content_md5=b"x" * 15)),
        ("content_settings", SimpleNamespace(content_md5=b"x" * 17)),
    ],
)
def test_invalid_properties_before_local_writes(
    tmp_path: Path, blob: Mock, field: str, value: object
) -> None:
    properties = blob.get_blob_properties.return_value
    if value is None:
        delattr(properties, field)
    else:
        setattr(properties, field, value)
    with pytest.raises(FileIntegrityError) as caught:
        _storage(tmp_path / "cache").download_to_cache(NAME)
    if field == "content_settings":
        assert "whole-blob Content-MD5" in str(caught.value)
    blob.get_blob_properties.assert_called_once()
    blob.download_blob.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("hit", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        {"etag": '"v2"'},
        {"size": 7},
        {"content_settings": _settings(b"edited")},
        {"content_settings": None},
    ],
)
def test_remote_drift(
    target: Path, blob: Mock, change: dict[str, object], *, hit: bool
) -> None:
    previous = DATA if hit else b"old"
    target.write_bytes(previous)
    initial = blob.get_blob_properties.return_value
    final = SimpleNamespace(**(vars(initial) | change))
    blob.get_blob_properties.side_effect = [initial, final]
    with pytest.raises(FileIntegrityError):
        _storage(target.parents[1]).download_to_cache(NAME)
    assert blob.download_blob.call_count == int(not hit)
    assert target.read_bytes() == previous
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (ResourceNotFoundError(SERVICE_ERROR), FileNotFoundError),
        (ClientAuthenticationError(SERVICE_ERROR), PermissionError),
        (ServiceRequestError(SERVICE_ERROR), OSError),
        (RuntimeError(SERVICE_ERROR), OSError),
    ],
)
@pytest.mark.parametrize("final", [True, False])
def test_remote_failure_even_with_matching_copy(
    target: Path, blob: Mock, error: Exception, kind: type[OSError], *, final: bool
) -> None:
    checks = blob.get_blob_properties
    checks.side_effect = [checks.return_value, error] if final else [error]
    with pytest.raises(kind) as caught:
        _storage(target.parents[1]).download_to_cache(NAME)
    assert type(caught.value) is kind
    assert caught.value.__cause__ is caught.value.__context__ is None
    diagnostic = str(caught.value)
    assert all(text in diagnostic for text in ("Azure", "download", NAME))
    assert all(
        text not in diagnostic for text in ("SECRET", "private.example", "token")
    )
    blob.download_blob.assert_not_called()
    assert target.read_bytes() == DATA


def _broken_stream() -> Iterator[bytes]:
    yield b"abc"
    raise OSError(SERVICE_ERROR)


@pytest.mark.parametrize("difference", [-1, 1])
def test_wrong_size_with_matching_checksum(
    tmp_path: Path, blob: Mock, difference: int
) -> None:
    blob.get_blob_properties.return_value.size += difference
    with pytest.raises(FileIntegrityError, match="size"):
        _storage(tmp_path).download_to_cache(NAME)
    (directory,) = tmp_path.iterdir()
    assert not list(directory.iterdir())


def test_stage_edited_between_chunks(target: Path, blob: Mock) -> None:
    # Exceed the file buffer so the first chunk is on disk before the edit.
    first = b"a" * 100_000
    _set_data(blob, first + b"b")

    def chunks() -> Iterator[bytes]:
        yield first
        (stage,) = target.parents[1].glob("*/*.stage")
        with stage.open("r+b") as other:
            other.write(b"c")
        yield b"b"

    blob.download_blob.return_value.chunks.side_effect = chunks
    with pytest.raises(FileIntegrityError, match="Content-MD5"):
        _storage(target.parents[1]).download_to_cache(NAME)
    assert list(target.parents[1].glob("*/*")) == [target]
    assert target.read_bytes() == DATA


def test_stage_edited_during_recheck(tmp_path: Path, blob: Mock) -> None:
    def inspect() -> SimpleNamespace:
        if blob.get_blob_properties.call_count > 1:
            (stage,) = tmp_path.glob("*/*.stage")
            stage.write_bytes(b"corrupted")
        return blob.get_blob_properties.return_value

    blob.get_blob_properties.side_effect = inspect
    with pytest.raises(FileIntegrityError, match="staged file changed"):
        _storage(tmp_path).download_to_cache(NAME)
    (directory,) = tmp_path.iterdir()
    assert not list(directory.iterdir())


@pytest.mark.parametrize(
    ("fault", "kind"),
    [
        ("condition", FileIntegrityError),
        ("interrupted", OSError),
        ("short", FileIntegrityError),
        ("oversized", FileIntegrityError),
        ("corrupt", FileIntegrityError),
        ("disappeared", FileNotFoundError),
    ],
)
@pytest.mark.parametrize("existing", [True, False])
def test_failed_transfer(
    target: Path,
    blob: Mock,
    fault: str,
    kind: type[OSError],
    *,
    existing: bool,
) -> None:
    if existing:
        target.write_bytes(b"old")
    else:
        target.unlink()
    chunks = blob.download_blob.return_value.chunks
    checks = blob.get_blob_properties
    if fault == "condition":
        blob.download_blob.side_effect = ResourceModifiedError(SERVICE_ERROR)
    elif fault == "interrupted":
        chunks.side_effect = _broken_stream
    elif fault == "short":
        chunks.return_value = [b"abc"]
    elif fault == "oversized":
        chunks.return_value = [b"abc", b"defg"]
    elif fault == "corrupt":
        chunks.return_value = [b"abc", b"deg"]
    elif fault == "disappeared":
        checks.side_effect = [checks.return_value, ResourceNotFoundError(SERVICE_ERROR)]
    with pytest.raises(kind) as caught:
        _storage(target.parents[1]).download_to_cache(NAME)
    assert type(caught.value) is kind
    assert caught.value.__cause__ is caught.value.__context__ is None
    assert "SECRET" not in str(caught.value)
    if existing:
        assert target.read_bytes() == b"old"
    assert list(target.parent.iterdir()) == ([target] if existing else [])


def test_failed_replace_preserves_existing_copy(
    target: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target.write_bytes(b"old")
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError(SERVICE_ERROR)))
    with pytest.raises(OSError, match="download") as caught:
        _storage(target.parents[1]).download_to_cache(NAME)
    assert caught.value.__cause__ is caught.value.__context__ is None
    assert "SECRET" not in str(caught.value)
    assert target.read_bytes() == b"old"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize(
    "kind", ["directory", "fifo", "file_parent", "root_link", "parent_link", "link"]
)
def test_unsafe_destination(
    target: Path, tmp_path: Path, blob: Mock, kind: str
) -> None:
    target.unlink()
    other = tmp_path / "other"
    if kind == "file_parent":
        target.parent.rmdir()
        target.parent.write_bytes(b"mine")
    elif kind == "directory":
        target.mkdir()
    elif kind == "fifo":
        os.mkfifo(target)
    elif kind in {"root_link", "parent_link"}:
        target.parent.rmdir()
        alias = target.parent
        if kind == "root_link":
            alias = alias.parent
            alias.rmdir()
        other.mkdir()
        alias.symlink_to(other)
    else:
        other.write_bytes(b"mine")
        target.symlink_to(other)
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="path"):
        _storage(target.parents[1]).download_to_cache(NAME)
    blob.download_blob.assert_not_called()
    assert set(tmp_path.rglob("*")) == before


def test_parent_swapped_during_download(
    target: Path, tmp_path: Path, blob: Mock
) -> None:
    target.write_bytes(b"old")
    moved = tmp_path / "moved"
    other = tmp_path / "other"
    other.mkdir()

    def swap_parent() -> Iterator[bytes]:
        yield b"abc"
        target.parent.rename(moved)
        (stage,) = moved.glob("*.stage")
        (other / stage.name).write_bytes(b"unrelated")
        target.parent.symlink_to(other)
        yield b"def"

    blob.download_blob.return_value.chunks.side_effect = swap_parent
    with pytest.raises(ValueError, match="path"):
        _storage(target.parents[1]).download_to_cache(NAME)
    assert target.parent.is_symlink()
    assert list(moved.iterdir()) == [moved / target.name]
    assert (moved / target.name).read_bytes() == b"old"
    (unrelated,) = other.iterdir()
    assert unrelated.read_bytes() == b"unrelated"


def test_stage_swapped_before_stream_starts(
    target: Path, tmp_path: Path, blob: Mock
) -> None:
    target.write_bytes(b"old")
    other = tmp_path / "other"
    other.write_bytes(b"mine")

    def swap_stage(**_: object) -> Mock:
        (stage,) = target.parent.glob("*.stage")
        stage.unlink()
        stage.symlink_to(other)
        return blob.download_blob.return_value

    blob.download_blob.side_effect = swap_stage
    with pytest.raises(ValueError, match="path"):
        _storage(target.parents[1]).download_to_cache(NAME)
    assert target.read_bytes() == b"old"
    assert other.read_bytes() == b"mine"
    (link,) = target.parent.glob("*.stage")
    assert link.is_symlink()


@pytest.mark.parametrize("hit", [True, False])
def test_target_swapped_during_recheck(
    target: Path, tmp_path: Path, blob: Mock, *, hit: bool
) -> None:
    if not hit:
        target.write_bytes(b"old")
    other = tmp_path / "other"
    other.write_bytes(b"mine")

    def inspect() -> SimpleNamespace:
        if blob.get_blob_properties.call_count > 1:
            target.unlink()
            target.symlink_to(other)
        return blob.get_blob_properties.return_value

    blob.get_blob_properties.side_effect = inspect
    with pytest.raises(ValueError, match="path"):
        _storage(target.parents[1]).download_to_cache(NAME)
    assert blob.download_blob.call_count == int(not hit)
    assert target.is_symlink()
    assert other.read_bytes() == b"mine"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("interrupted", [True, False])
def test_overlapping_misses(target: Path, blob: Mock, *, interrupted: bool) -> None:
    target.unlink()
    store = _storage(target.parents[1])
    stages = []

    def second() -> Iterator[bytes]:
        stages.extend(target.parent.glob("*.stage"))
        yield b"abc"
        assert not target.exists()
        yield b"def"

    def first() -> Iterator[bytes]:
        yield b"abc"
        assert store.download_to_cache(NAME) == target
        assert target.read_bytes() == DATA
        if interrupted:
            raise OSError(SERVICE_ERROR)
        yield b"def"

    blob.download_blob.return_value.chunks.side_effect = [first(), second()]
    if interrupted:
        with pytest.raises(OSError, match="download"):
            store.download_to_cache(NAME)
    else:
        assert store.download_to_cache(NAME) == target
    first_stage, second_stage = stages
    assert first_stage != second_stage
    assert target.read_bytes() == DATA
    assert list(target.parent.iterdir()) == [target]
