import os
import stat
from pathlib import Path
from unittest.mock import Mock

import dagster as dg
import pytest

from cfc_dagster_utils.storage import LocalFileStorageResource

_PRIVATE_MODE = 0o600
_SHARED_MODE = 0o640


def test_definitions_defer_access_until_execution(tmp_path: Path) -> None:
    root = tmp_path / "inputs"
    storage = LocalFileStorageResource(root_directory=str(root))

    @dg.asset
    def export(local: LocalFileStorageResource) -> None:
        with local.atomic_write("exports/data") as candidate:
            candidate.write_bytes(b"complete")

    resources = {"local": storage}
    dg.Definitions.validate_loadable(
        dg.Definitions(assets=[export], resources=resources)
    )
    assert not root.exists()
    assert dg.materialize_to_memory([export], resources=resources).success
    assert (root / "exports/data").read_bytes() == b"complete"


@pytest.mark.parametrize("root", ["", " ", "invalid\x00root"])
def test_invalid_root(root: str) -> None:
    with pytest.raises(ValueError, match="root_directory"):
        LocalFileStorageResource(root_directory=root)


@pytest.mark.parametrize(
    "options",
    [{"file_mode": mode} for mode in (-1, 0o1000, 0o4640, 640, True, "0640", None)],
)
def test_invalid_file_mode(tmp_path: Path, options: dict) -> None:
    with pytest.raises(ValueError, match="file_mode"):
        LocalFileStorageResource(root_directory=tmp_path, **options)


def test_publish_with_configured_permissions(tmp_path: Path) -> None:
    private = LocalFileStorageResource(root_directory=tmp_path)
    shared = LocalFileStorageResource(root_directory=tmp_path, file_mode=_SHARED_MODE)
    target = shared.resolve_path("data")
    original_mode = tmp_path.stat().st_mode
    with shared.atomic_write("data") as stage:
        stage.write_bytes(b"first")
        assert stat.S_IMODE(stage.stat().st_mode) == _PRIVATE_MODE
    assert stat.S_IMODE(target.stat().st_mode) == _SHARED_MODE
    with private.atomic_write("data") as stage:
        stage.write_bytes(b"second")
        assert stat.S_IMODE(target.stat().st_mode) == _SHARED_MODE
    assert stat.S_IMODE(target.stat().st_mode) == _PRIVATE_MODE
    assert tmp_path.stat().st_mode == original_mode


def test_failed_permission_change_preserves_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path, file_mode=_SHARED_MODE)
    target = storage.resolve_path("data")
    target.write_bytes(b"previous")
    original = target.stat()
    with monkeypatch.context() as patch:
        patch.setattr(os, "fchmod", Mock(side_effect=PermissionError("denied")))
        with (
            pytest.raises(PermissionError, match=r"replace.*data.*denied"),
            storage.atomic_write("data") as candidate,
        ):
            candidate.write_bytes(b"replacement")
    assert list(tmp_path.iterdir()) == [target]
    assert target.stat().st_mode == original.st_mode
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize(
    "location", ["01.1.01/data.v1.csv", Path("01.1.01/data.v1.csv")]
)
def test_atomic_write_and_resolve(tmp_path: Path, location: str | Path) -> None:
    first = LocalFileStorageResource(root_directory=tmp_path / "first")
    second = LocalFileStorageResource(root_directory=tmp_path / "second")
    target = first.resolve_path(location)
    assert target == tmp_path / "first/01.1.01/data.v1.csv"
    assert not list(tmp_path.iterdir())

    with first.atomic_write(location) as original:
        assert original.parent == target.parent
        original.write_bytes(b"old")
        assert not target.exists()

    with first.atomic_write(location) as replacement:
        assert replacement.parent == target.parent
        assert replacement != original
        replacement.write_bytes(b"partial")
        assert first.resolve_path(location).read_bytes() == b"old"
        with second.atomic_write(location) as other:
            other.write_bytes(b"independent")
        replacement.write_bytes(b"complete")
        assert target.read_bytes() == b"old"
    assert target.read_bytes() == b"complete"
    assert second.resolve_path(location).read_bytes() == b"independent"
    assert list(target.parent.iterdir()) == [target]


def _assert_rejected(storage: LocalFileStorageResource, location: str | Path) -> None:
    with pytest.raises(ValueError, match=r"Local storage.*resolve"):
        storage.resolve_path(location)
    with (
        pytest.raises(ValueError, match=r"Local storage.*stage"),
        storage.atomic_write(location),
    ):
        pytest.fail("unsafe staging file")


@pytest.mark.parametrize(
    "location",
    [
        "",
        ".",
        "a/../b",
        Path("../outside"),
        "a//b",
        "a/./b",
        "x\x00y",
        r"..\a",
        "C:/file",
        "x/C:file",
    ],
)
def test_invalid_locations(tmp_path: Path, location: str | Path) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    _assert_rejected(storage, location)
    _assert_rejected(storage, tmp_path / "absolute")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("link", ["root", "root/dir", "root/dir/name"])
def test_unsafe_link(tmp_path: Path, link: str) -> None:
    external = tmp_path / "external"
    external.mkdir()
    victim = external / "name"
    victim.write_bytes(b"unchanged")
    alias = tmp_path / link
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.symlink_to(victim if alias.name == "name" else external)
    storage = LocalFileStorageResource(root_directory=tmp_path / "root")
    _assert_rejected(storage, "dir/name")
    assert victim.read_bytes() == b"unchanged"
    assert list(external.iterdir()) == [victim]


def test_nonregular_targets_and_parents(tmp_path: Path) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    (tmp_path / "directory").mkdir()
    (tmp_path / "file").touch()
    _assert_rejected(storage, "directory")
    _assert_rejected(storage, "file/nested")


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("fault", ["caller", "replace"])
def test_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, *, existing: bool
) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    target = storage.resolve_path("file")
    if existing:
        target.write_bytes(b"old")
    unrelated = tmp_path / ".someone-else.stage"
    unrelated.write_bytes(b"other")
    before = set(tmp_path.iterdir())
    if fault == "replace":
        monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("disk full")))
    error = ValueError("invalid candidate")

    def write() -> None:
        with storage.atomic_write("file") as candidate:
            candidate.write_bytes(b"partial")
            if fault == "caller":
                raise error

    with pytest.raises((OSError, ValueError)) as caught:
        write()
    if fault == "caller":
        assert caught.value is error
    else:
        assert type(caught.value) is OSError
        assert "Local storage failed to replace 'file': disk full" in str(caught.value)
    assert set(tmp_path.iterdir()) == before
    assert unrelated.read_bytes() == b"other"
    if existing:
        assert target.read_bytes() == b"old"


def test_denied_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    monkeypatch.setattr(Path, "lstat", Mock(side_effect=PermissionError("denied")))
    with pytest.raises(
        PermissionError, match=r"Local storage.*resolve.*dir/name.*denied"
    ):
        storage.resolve_path("dir/name")
    with (
        pytest.raises(PermissionError, match=r"Local storage.*stage.*dir/name.*denied"),
        storage.atomic_write("dir/name"),
    ):
        pytest.fail("unexpected write")


def test_replaced_candidate_is_neither_published_nor_deleted(tmp_path: Path) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    target = storage.resolve_path("file")
    target.write_bytes(b"old")
    other = tmp_path / "other"
    other.write_bytes(b"unrelated")
    with (
        pytest.raises(ValueError, match="Temporary file changed"),
        storage.atomic_write("file") as candidate,
    ):
        other.replace(candidate)
    assert target.read_bytes() == b"old"
    assert candidate.read_bytes() == b"unrelated"


def test_parent_swapped_before_commit(tmp_path: Path) -> None:
    storage = LocalFileStorageResource(root_directory=tmp_path)
    target = storage.resolve_path("dir/file")
    target.parent.mkdir()
    target.write_bytes(b"old")
    external = tmp_path / "other"
    external.mkdir()
    moved = tmp_path / "moved"

    def swap_parent(candidate: Path) -> None:
        candidate.write_bytes(b"candidate")
        target.parent.rename(moved)
        target.parent.symlink_to(external)
        (external / candidate.name).write_bytes(b"unrelated")

    with (
        pytest.raises(ValueError, match="Unsafe destination parent"),
        storage.atomic_write("dir/file") as candidate,
    ):
        swap_parent(candidate)
    assert list(moved.iterdir()) == [moved / "file"]
    assert (moved / "file").read_bytes() == b"old"
    assert (external / candidate.name).read_bytes() == b"unrelated"
    assert not target.exists()
