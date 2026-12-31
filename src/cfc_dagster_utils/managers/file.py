from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, get_args, get_origin

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.serializers import FileSerializer
from cfc_dagster_utils.serializers._candidate import output_metadata
from cfc_dagster_utils.storage._managed import acquire_path, stage_file
from cfc_dagster_utils.storage._paths import validate_relative_path

try:
    import dagster as dg
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="dagster",
        dependency_name="dagster",
        extra="dagster",
    )

_PLACEHOLDER = "{partition_key}"


def _safe_name(value: str) -> str:
    return "<URL>" if "://" in value else value.partition("?")[0]


@contextmanager
def _file_operation(
    operation: str,
    asset_key: dg.AssetKey,
    storage: object,
    location: object,
    key: str | None = None,
) -> Iterator[None]:
    try:
        yield
    except Exception as error:
        name = asset_key.to_user_string()
        description = f"Cannot {operation} asset {name!r}"
        if key is not None:
            description += f" partition {_safe_name(key)!r}"
        description += f" on {type(storage).__name__}"
        if isinstance(location, str):
            description += f" at {_safe_name(location)!r}"
        if isinstance(error, OSError) and error.strerror:
            error.strerror = f"{description}: {error.strerror}"
        elif type(error) in {ValueError, TypeError} or (
            isinstance(error, OSError) and len(error.args) == 1
        ):
            error.args = (f"{description}: {error}",)
        else:
            # Preserve structured serializer exceptions such as JSONDecodeError.
            error.add_note(description)
        raise


def _single_partition(context: dg.InputContext | dg.OutputContext) -> str | None:
    if not context.has_asset_partitions:
        return None
    keys = context.asset_partition_keys
    if len(keys) != 1:
        msg = f"Expected exactly one asset partition, got {len(keys)}"
        raise ValueError(msg)
    return keys[0]


def _validate_segment(part: str) -> None:
    validate_relative_path(part)
    if "/" in part:
        msg = "An asset or partition key segment cannot contain a slash"
        raise ValueError(msg)


def _partition_segments(
    context: dg.InputContext | dg.OutputContext, key: str
) -> Sequence[str]:
    try:
        definition = context.asset_partitions_def
    except dg.DagsterInvariantViolationError:
        # Dagster's context builders also accept keys without a definition.
        definition = None
    if isinstance(definition, dg.MultiPartitionsDefinition):
        multi_key = definition.get_partition_key_from_str(key)
        return list(multi_key.keys_by_dimension.values())
    return [key]


def _explicit_path(template: object, key: str | None, operation: str) -> str:
    if not isinstance(template, str) or not template:
        msg = "relative_path must be a nonempty string"
        raise ValueError(msg)
    literal = template.replace(_PLACEHOLDER, "")
    if "{" in literal or "}" in literal:
        msg = "Unsupported relative_path placeholder, only {partition_key} is allowed"
        raise ValueError(msg)
    if key is None:
        if _PLACEHOLDER in template:
            msg = "Cannot use {partition_key} on an unpartitioned asset"
            raise ValueError(msg)
        return template
    if operation == "write" and _PLACEHOLDER not in template:
        msg = "Partitioned outputs require {partition_key} in relative_path"
        raise ValueError(msg)
    return template.replace(_PLACEHOLDER, key)


def _relative_path(
    context: dg.InputContext | dg.OutputContext,
    metadata: Mapping[str, object],
    serializer: FileSerializer[Any, object] | None,
    key: str | None,
    operation: str,
) -> str:
    parts = _partition_segments(context, key) if key is not None else []
    for part in parts:
        _validate_segment(part)
    if "relative_path" in metadata:
        location = _explicit_path(metadata["relative_path"], key, operation)
    else:
        if serializer is None:
            msg = "relative_path is required without a serializer"
            raise ValueError(msg)
        for part in context.asset_key.path:
            _validate_segment(part)
        extension = serializer.default_extension
        if not extension.startswith(".") or "/" in extension or extension == ".":
            msg = "Expected a filename extension with a leading dot"
            raise ValueError(msg)
        location = "/".join([*context.asset_key.path, *parts]) + extension
    validate_relative_path(location)
    return location


class FileIOManager(dg.ConfigurableIOManager):
    """Acquire checked paths or use a serializer to read and replace datasets."""

    file_storage_resource: dg.ResourceDependency[dg.ConfigurableResource]
    serializer: dg.ResourceDependency[FileSerializer[Any, object] | None]

    def __init__(
        self,
        *,
        file_storage_resource: dg.ConfigurableResource,
        serializer: FileSerializer[Any, object] | None = None,
    ) -> None:
        super().__init__(
            file_storage_resource=file_storage_resource, serializer=serializer
        )

    def load_input(self, context: dg.InputContext) -> object:
        """Read the upstream asset declaration, independently of AssetIn options."""
        upstream = context.upstream_output
        metadata = upstream.definition_metadata if upstream else {}
        by_partition = context.has_asset_partitions and (
            context.definition_metadata.get("load_by_partition") is True
        )
        storage = self.file_storage_resource
        serializer = self.serializer
        template = metadata.get("relative_path")
        with _file_operation("read", context.asset_key, storage, template):
            keys = (
                context.asset_partition_keys
                if by_partition
                else [_single_partition(context)]
            )
        # Validate the entire selection before accessing any files.
        locations = {}
        for key in keys:
            with _file_operation("read", context.asset_key, storage, template, key):
                locations[key] = _relative_path(
                    context, metadata, serializer, key, "read"
                )
        if not locations:
            return {}
        annotation = context.dagster_type.typing_type
        as_path = annotation is Path or (
            by_partition
            and get_origin(annotation) is dict
            and get_args(annotation) == (str, Path)
        )
        values = {}
        for key, location in locations.items():
            with _file_operation("read", context.asset_key, storage, location, key):
                if not as_path and serializer is None:
                    msg = "Request a Path or configure a serializer"
                    raise ValueError(msg)
                path = acquire_path(storage, location, metadata)
                values[key] = (
                    path if as_path or serializer is None else serializer.read(path)
                )
        return values if by_partition else next(iter(values.values()))

    def handle_output(self, context: dg.OutputContext, obj: object) -> None:
        """Report the candidate's details only after storage commits it."""
        metadata = context.definition_metadata
        storage = self.file_storage_resource
        serializer = self.serializer
        template = metadata.get("relative_path")
        with _file_operation("write", context.asset_key, storage, template):
            key = _single_partition(context)
        with _file_operation("write", context.asset_key, storage, template, key):
            if serializer is None:
                msg = f"Configure a serializer for {type(obj).__name__} outputs"
                raise ValueError(msg)
            location = _relative_path(context, metadata, serializer, key, "write")
        with (
            _file_operation("write", context.asset_key, storage, location, key),
            stage_file(storage, location) as candidate,
        ):
            serializer.write(obj, candidate)
            details = output_metadata(serializer, obj, candidate, location)
        context.add_output_metadata(details)
