import hashlib
import json
import os
import re
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4


@dataclass(frozen=True)
class Blob:
    name: str
    etag: str
    size_bytes: int


@dataclass(frozen=True)
class Owner:
    asset_key: list[str]
    account: str
    container: str
    selector_type: str
    selector: str
    destination: str

    def version(self, blobs: list[Blob]) -> str:
        source = [
            "azure-blob-v1",
            self.account,
            self.container,
            self.selector_type,
            self.selector,
            [asdict(b) for b in sorted(blobs, key=lambda b: b.name)],
        ]
        encoded = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, data: dict[str, object]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(data, sort_keys=True).encode())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _require(*, valid: bool) -> None:
    if not valid:
        msg = "Unsafe Azure publication state"
        raise ValueError(msg)


@dataclass(frozen=True)
class RecordedBlob:
    publication_id: str
    blob: Blob
    sha256: str
    mtime_ns: int

    def write(self, path: Path, owner: Owner) -> None:
        write_record(path, owner, [self])

    def copy_verified(self, source: Path, destination: Path) -> bool:
        if self._matching_mtime(source) is None:
            return False
        if _copy_digest(source, destination) == self.sha256:
            return True
        destination.unlink()
        return False

    def _matching_mtime(self, target: Path) -> int | None:
        try:
            info = target.stat()
        except FileNotFoundError:
            return None
        if info.st_size != self.blob.size_bytes or not stat.S_ISREG(info.st_mode):
            return None
        return info.st_mtime_ns

    def verified_mtime(
        self, target: Path, blob: Blob, *, trust_metadata: bool
    ) -> int | None:
        if self.blob != blob:
            return None
        mtime = self._matching_mtime(target)
        if mtime is None:
            return None
        if not trust_metadata or mtime != self.mtime_ns:
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                    return None
        return mtime


def _copy_digest(source: Path, destination: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as stream, destination.open("xb") as output:
        while chunk := stream.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def _verify_digest(path: Path, expected: str | None) -> None:
    with path.open("rb") as stream:
        _require(valid=hashlib.file_digest(stream, "sha256").hexdigest() == expected)


def write_record(path: Path, owner: Owner, members: list[RecordedBlob]) -> None:
    record = asdict(owner) | {
        "schema_version": 1,
        "publication_id": members[0].publication_id,
        "input_version": owner.version([m.blob for m in members]),
        "members": [
            asdict(m.blob) | {"sha256": m.sha256, "mtime_ns": m.mtime_ns}
            for m in members
        ],
    }
    _write_json(path, record)


def _read_record(path: Path, owner: Owner) -> list[RecordedBlob]:
    record = json.loads(path.read_bytes())
    _require(
        valid=type(record["schema_version"]) is int and record["schema_version"] == 1
    )
    _require(valid=all(record[k] == v for k, v in asdict(owner).items()))
    _require(valid=str(UUID(record["publication_id"])) == record["publication_id"])
    members = []
    for member in record["members"]:
        blob = Blob(member["name"], member["etag"], member["size_bytes"])
        _require(valid=isinstance(blob.etag, str) and bool(blob.etag))
        _require(valid=type(blob.size_bytes) is int and blob.size_bytes >= 0)
        _require(valid=type(member["mtime_ns"]) is int)
        _require(valid=re.fullmatch("[0-9a-f]{64}", member["sha256"]) is not None)
        members.append(
            RecordedBlob(
                record["publication_id"], blob, member["sha256"], member["mtime_ns"]
            )
        )
    _require(
        valid=bool(members)
        and record["input_version"] == owner.version([m.blob for m in members])
    )
    return members


_IDENTITY_FIELDS = 4


def _identity(path: Path) -> list[int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def _check_paths(root: Path, *paths: Path, directory: bool = False) -> None:
    _require(valid=not root.is_symlink())
    for path in paths:
        current = root
        for part in path.relative_to(root).parts:
            _require(valid=part != "..")
            current /= part
            _require(valid=not current.is_symlink())
        _require(
            valid=not path.exists() or (path.is_dir() if directory else path.is_file())
        )


@dataclass
class Transaction:
    """Journal file identities across renames and record recovery intent before IO."""

    publication_id: str
    destination: str
    staging: str
    previous: str
    prior_id: str | None
    original: list[int] | None
    progress: str = "staging"
    backup: list[int] | None = None
    backup_sha256: str | None = None
    prepared: list[int] | None = None
    sha256: str | None = None
    recovery: str | None = None

    def validate(self, owner: Owner) -> None:
        _require(valid=self.recovery in (None, "discard", "restore"))
        _require(valid=self.progress != "backed_up" or self.original is not None)
        _require(valid=str(UUID(self.publication_id)) == self.publication_id)
        _require(valid=self.destination == owner.destination)
        target = Path(self.destination)
        for name, suffix in ((self.staging, "stage"), (self.previous, "previous")):
            expected = target.with_name(f".{self.publication_id}.{suffix}")
            _require(valid=name == expected.as_posix() and expected != target)
        if self.prior_id is not None:
            _require(
                valid=str(UUID(self.prior_id)) == self.prior_id != self.publication_id
            )
        for identity in (self.original, self.backup, self.prepared):
            if identity is not None:
                _require(
                    valid=isinstance(identity, list)
                    and len(identity) == _IDENTITY_FIELDS
                    and all(type(i) is int for i in identity)
                )
        _require(
            valid=owner.selector_type == "prefix"
            or self.original is None
            or self.prior_id is not None
        )
        _require(
            valid=(self.backup is None)
            == (self.original is None or self.progress == "staging")
        )
        if self.progress in ("prepared", "published"):
            _require(
                valid=self.prepared is not None
                and self.sha256 is not None
                and re.fullmatch("[0-9a-f]{64}", self.sha256) is not None
            )
        else:
            _require(
                valid=self.progress in ("staging", "backed_up")
                and self.prepared is None
                and self.sha256 is None
            )


class Publication:
    def __init__(self, root: Path, destination: str) -> None:
        self.root = root
        self.target = root / destination
        key = hashlib.sha256(destination.encode()).hexdigest()
        self.record = root / ".cfc-dagster-utils/azure" / f"{key}.json"
        self.pending = self.record.with_suffix(".pending.json")
        self.id = str(uuid4())
        self.stage = self.target.with_name(f".{self.id}.stage")
        self.previous = self.target.with_name(f".{self.id}.previous")
        self.transaction: Transaction

    def validate(self, owner: Owner) -> RecordedBlob | None:
        _check_paths(
            self.root, self.target, self.record, self.pending, self.stage, self.previous
        )
        record = None
        if self.record.exists():
            (record,) = _read_record(self.record, owner)
            _require(valid=record.blob.name == owner.selector)
        committed = record.publication_id if record else None
        if self.pending.exists():
            self._recover(owner, committed, record.sha256 if record else None)
        _require(valid=not self.stage.exists() and not self.previous.exists())
        _require(valid=committed is not None or not self.target.exists())
        self.transaction = Transaction(
            self.id,
            owner.destination,
            self.stage.relative_to(self.root).as_posix(),
            self.previous.relative_to(self.root).as_posix(),
            committed,
            _identity(self.target),
        )
        return record

    def _recover(self, owner: Owner, committed: str | None, digest: str | None) -> None:
        data = json.loads(self.pending.read_bytes())
        tx = Transaction(**data)
        _require(valid=data == asdict(tx))
        tx.validate(owner)
        stage, previous = self.root / tx.staging, self.root / tx.previous
        _check_paths(self.root, stage, previous)
        if tx.progress == "staging" and tx.original is not None:
            # The download starts only after recording a completed backup.
            _require(valid=not stage.exists())
        if tx.progress != "staging" and previous.exists():
            _require(valid=tx.backup is not None and _identity(previous) == tx.backup)
            _verify_digest(previous, tx.backup_sha256)
        if committed == tx.publication_id:
            _require(
                valid=tx.progress in ("prepared", "published")
                and not stage.exists()
                and tx.recovery is None
            )
            _verify_promotion(self.target, tx)
            _require(valid=digest == tx.sha256)
            previous.unlink(missing_ok=True)
        else:
            _require(valid=committed == tx.prior_id)
            if tx.recovery is None and tx.backup is not None:
                _require(valid=previous.exists())
            self._rollback(tx, stage, previous)
        self.pending.unlink()

    def _rollback(self, tx: Transaction, stage: Path, previous: Path) -> None:
        current = _identity(self.target)
        if tx.recovery == "discard" or (
            tx.recovery is None
            and current == tx.original
            and (tx.prepared is None or stage.exists())
        ):
            _require(valid=current == tx.original and tx.progress != "published")
            _require(valid=tx.original is not None or not previous.exists())
            if stage.exists() and tx.prepared is not None:
                _require(valid=_identity(stage) == tx.prepared)
            tx.recovery = "discard"
            _write_json(self.pending, asdict(tx))
            stage.unlink(missing_ok=True)
            previous.unlink(missing_ok=True)
            return

        # A restore consumes the backup atomically. Its identity survives the rename.
        if tx.recovery == "restore" and not previous.exists() and current == tx.backup:
            _require(valid=not stage.exists())
            if tx.backup is not None:
                _verify_digest(self.target, tx.backup_sha256)
            return
        if current is not None:
            _require(
                valid=not stage.exists() and tx.progress in ("prepared", "published")
            )
            _verify_promotion(self.target, tx)
        else:
            _require(valid=tx.backup is not None and tx.progress != "published")
            if tx.prepared is not None and (stage.exists() or tx.recovery is None):
                _require(valid=_identity(stage) == tx.prepared)
        _require(valid=previous.exists() == (tx.original is not None))
        tx.recovery = "restore"
        _write_json(self.pending, asdict(tx))
        stage.unlink(missing_ok=True)
        if tx.backup is not None:
            previous.replace(self.target)
        else:
            self.target.unlink()

    def _progress(self, step: str) -> None:
        self.transaction.progress = step
        _write_json(self.pending, asdict(self.transaction))

    @contextmanager
    def staging(self) -> Iterator[Path]:
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.record.parent.mkdir(parents=True, exist_ok=True)
        self._progress("staging")
        try:
            if self.transaction.original is not None:
                self.transaction.backup_sha256 = _copy_digest(
                    self.target, self.previous
                )
                shutil.copystat(self.target, self.previous)
                self.transaction.backup = _identity(self.previous)
                self._progress("backed_up")
            yield self.stage
        except Exception:
            if self.transaction.prepared is None:
                _check_paths(
                    self.root,
                    self.target,
                    self.record,
                    self.pending,
                    self.stage,
                    self.previous,
                )
                self.transaction.recovery = "discard"
                _write_json(self.pending, asdict(self.transaction))
                self.stage.unlink(missing_ok=True)
                self.previous.unlink(missing_ok=True)
                self.pending.unlink()
            raise

    def publish(self, owner: Owner, blob: Blob, digest: str) -> bool:
        _check_paths(
            self.root, self.target, self.record, self.pending, self.stage, self.previous
        )
        record = RecordedBlob(self.id, blob, digest, self.stage.stat().st_mtime_ns)
        self.transaction.prepared = _identity(self.stage)
        self.transaction.sha256 = digest
        self._progress("prepared")
        self.stage.replace(self.target)
        self._progress("published")
        record.write(self.record, owner)
        try:
            self.previous.unlink(missing_ok=True)
            self.pending.unlink()
        except OSError:
            return False
        return True


def _verify_promotion(target: Path, tx: Transaction) -> None:
    _require(valid=tx.prepared is not None and _identity(target) == tx.prepared)
    _verify_digest(target, tx.sha256)


def case_sensitive(path: Path) -> bool:
    while not path.exists() and path.parent != path:
        path = path.parent
    for parent in (path, *path.parents):
        alternate = parent.with_name(parent.name.swapcase()) if parent.name else parent
        if alternate.name != parent.name:
            return not alternate.exists() or not alternate.samefile(parent)
    return False


def map_prefix(prefix: str, blobs: list[Blob], target: Path) -> dict[Path, Blob]:
    _require(valid=bool(blobs))
    sensitive = case_sensitive(target.parent)
    files: dict[Path, Blob] = {}
    seen: dict[str, Path] = {}
    directories = set()
    for blob in blobs:
        _require(valid=blob.name.startswith(prefix))
        relative = blob.name.removeprefix(prefix)
        parts = relative.split("/")
        _require(
            valid="\\" not in relative
            and "\x00" not in relative
            and all(
                part not in {"", ".", ".."} and not PureWindowsPath(part).drive
                for part in parts
            )
        )
        path = Path(relative)
        _require(valid=path not in files and path not in directories)
        for parent in path.parents:
            _require(valid=parent not in files)
            directories.add(parent)
        if not sensitive:
            for item in (path, *path.parents):
                key = item.as_posix()
                _require(valid=seen.setdefault(key.casefold(), item).as_posix() == key)
        files[path] = blob
    return files


Inventory = dict[str, list[int]]


def _inventory(tree: Path) -> Inventory:
    entries: Inventory = {}
    if not tree.exists():
        return entries
    for parent, dirs, files in os.walk(tree, onerror=_raise_io):
        for name in dirs + files:
            path = Path(parent) / name
            _require(valid=not path.is_symlink() and (path.is_file() or path.is_dir()))
            identity = _identity(path)
            if identity is None:
                raise FileNotFoundError
            entries[path.relative_to(tree).as_posix()] = (
                identity[:2] if path.is_dir() else identity
            )
    return entries


def _raise_io(error: OSError) -> None:
    raise error


def _manifest(digests: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def _verify_tree(tree: Path, tx: "TreeTransaction", entries: Inventory) -> None:
    _require(
        valid=tx.prepared is not None
        and _identity(tree) == tx.prepared
        and entries == tx.new_files
    )
    digests = {}
    for name, identity in entries.items():
        if len(identity) == _IDENTITY_FIELDS:
            with (tree / name).open("rb") as stream:
                digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    _require(valid=_manifest(digests) == tx.sha256)


@dataclass(kw_only=True)
class TreeTransaction(Transaction):
    old_files: Inventory
    new_files: Inventory
    stage_id: list[int] | None = None
    planned: dict[str, str] = field(default_factory=dict)

    def check_stage(self, stage: Path, entries: Inventory) -> None:
        identity = _identity(stage)
        _require(valid=identity is not None and identity[:2] == self.stage_id)
        if self.prepared is None:
            # Before completion only the planned names and file types are known.
            _require(
                valid=all(
                    self.planned.get(name)
                    == ("file" if len(value) == _IDENTITY_FIELDS else "directory")
                    for name, value in entries.items()
                )
            )
        elif self.recovery is None:
            _verify_tree(stage, self, entries)


def _cleanup_tree(tree: Path, identity: list[int] | None, expected: Inventory) -> None:
    if tree.exists():
        current = _identity(tree)
        _require(
            valid=identity is not None
            and current is not None
            and current[:2] == identity[:2]
        )
        _require(valid=all(expected.get(k) == v for k, v in _inventory(tree).items()))
        shutil.rmtree(tree)


class TreePublication(Publication):
    """Reserve the old directory by rename until the ownership record commits."""

    def validate_tree(self, owner: Owner) -> list[RecordedBlob]:
        _check_paths(self.root, self.record, self.pending)
        _check_paths(self.root, self.target, self.stage, self.previous, directory=True)
        _require(valid=not self.stage.exists() and not self.previous.exists())
        members = _read_record(self.record, owner) if self.record.exists() else []
        committed = members[0].publication_id if members else None
        allowed = (
            map_prefix(owner.selector, [m.blob for m in members], self.target)
            if members
            else {}
        )
        if self.pending.exists():
            digests = {
                path.as_posix(): m.sha256
                for path, m in zip(allowed, members, strict=True)
            }
            self._recover_tree(owner, committed, _manifest(digests))
        entries = _inventory(self.target)
        _require(valid=bool(members) or not entries)
        _require(
            valid=all(
                Path(k) in allowed
                for k, v in entries.items()
                if len(v) == _IDENTITY_FIELDS
            )
        )
        self.tree = TreeTransaction(
            self.id,
            owner.destination,
            self.stage.relative_to(self.root).as_posix(),
            self.previous.relative_to(self.root).as_posix(),
            committed,
            _identity(self.target),
            old_files=entries,
            new_files={},
        )
        self.transaction = self.tree
        return members

    def _recover_tree(self, owner: Owner, committed: str | None, digest: str) -> None:
        data = json.loads(self.pending.read_bytes())
        tx = TreeTransaction(**data)
        _require(valid=data == asdict(tx))
        tx.validate(owner)
        _require(valid=tx.progress != "backed_up" and tx.backup in (None, tx.original))
        _require(valid=tx.recovery in (None, "restore"))
        _require(valid=tx.prepared is None or tx.prepared[:2] == tx.stage_id)
        _require(valid=tx.prior_id is not None or not tx.old_files)
        stage, previous = self.root / tx.staging, self.root / tx.previous
        _check_paths(self.root, stage, previous, directory=True)
        entries = _inventory(self.target)
        staged = _inventory(stage)
        if committed == tx.publication_id:
            _require(
                valid=tx.recovery is None and not stage.exists() and digest == tx.sha256
            )
            _verify_tree(self.target, tx, entries)
            _cleanup_tree(previous, tx.original, tx.old_files)
        else:
            _require(valid=committed == tx.prior_id)
            self._restore_tree(tx, stage, previous, entries, staged)
        self.pending.unlink()

    def _restore_tree(
        self,
        tx: TreeTransaction,
        stage: Path,
        previous: Path,
        entries: Inventory,
        staged: Inventory,
    ) -> None:
        current = _identity(self.target)
        if previous.exists():
            _require(
                valid=tx.backup is not None
                and _identity(previous) == tx.backup
                and _inventory(previous) == tx.old_files
            )
        if stage.exists():
            tx.check_stage(stage, staged)
        promoted = current is not None and current != tx.original
        if promoted:
            _require(
                valid=not stage.exists()
                and previous.exists() == (tx.original is not None)
            )
            _verify_tree(self.target, tx, entries)
        elif previous.exists():
            _require(valid=current is None and stage.exists())
        else:
            _require(valid=current == tx.original and entries == tx.old_files)
            _require(
                valid=tx.prepared is None or stage.exists() or tx.recovery is not None
            )
        _require(
            valid=tx.progress != "published" or promoted or tx.recovery == "restore"
        )
        # Journal the rollback before moving the replacement back to staging.
        tx.recovery = "restore"
        _write_json(self.pending, asdict(tx))
        if promoted:
            self.target.replace(stage)
        if previous.exists():
            previous.replace(self.target)
        if tx.prepared:
            _cleanup_tree(stage, tx.prepared, tx.new_files)
        elif stage.exists():
            shutil.rmtree(stage)

    @contextmanager
    def stage_tree(self, files: dict[Path, Blob]) -> Iterator[Path]:
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.record.parent.mkdir(parents=True, exist_ok=True)
        self._progress("staging")
        self.stage.mkdir()
        info = self.stage.stat()
        self.tree.stage_id = [info.st_dev, info.st_ino]
        for path in files:
            self.tree.planned[path.as_posix()] = "file"
            for parent in path.parents:
                if parent.parts:
                    self.tree.planned[parent.as_posix()] = "directory"
        self._progress("staging")
        try:
            yield self.stage
        except Exception:
            if self.tree.prepared is None:
                _check_paths(self.root, self.stage, directory=True)
                self.tree.check_stage(self.stage, _inventory(self.stage))
                shutil.rmtree(self.stage)
                self.pending.unlink()
            raise

    def publish_tree(self, owner: Owner, members: list[RecordedBlob]) -> bool:
        _check_paths(self.root, self.record, self.pending)
        _check_paths(self.root, self.target, self.stage, self.previous, directory=True)
        tx = self.tree
        _require(
            valid=not self.previous.exists()
            and _identity(self.target) == tx.original
            and _inventory(self.target) == tx.old_files
        )
        staged = _inventory(self.stage)
        tx.check_stage(self.stage, staged)
        tx.planned.clear()
        tx.new_files = staged
        digests = {m.blob.name.removeprefix(owner.selector): m.sha256 for m in members}
        _require(
            valid=set(digests)
            == {k for k, v in tx.new_files.items() if len(v) == _IDENTITY_FIELDS}
        )
        tx.prepared = _identity(self.stage)
        tx.sha256 = _manifest(digests)
        tx.backup = tx.original
        self._progress("prepared")
        if tx.original:
            self.target.replace(self.previous)
        try:
            self.stage.replace(self.target)
        except Exception:
            if (
                self.stage.exists()
                and self.previous.exists()
                and not self.target.exists()
            ):
                self.previous.replace(self.target)
            raise
        self._progress("published")
        write_record(self.record, owner, members)
        try:
            _cleanup_tree(self.previous, tx.original, tx.old_files)
            self.pending.unlink()
        except OSError:
            return False
        return True
