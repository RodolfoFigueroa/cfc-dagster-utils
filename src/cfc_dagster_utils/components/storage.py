"""Register one storage resource and its file managers from a Dagster component."""

from abc import abstractmethod
from importlib import import_module
from typing import Annotated, Any

from cfc_dagster_utils._optional import raise_optional_dependency_error

try:
    import dagster as dg
    from pydantic import Field, StrictInt
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error, import_name="dagster", dependency_name="dagster", extra="dagster"
    )

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers import FileSerializer
from cfc_dagster_utils.storage import LocalFileStorageResource

# Import only the requested format, using fixed module and class names.
_SERIALIZERS = {
    "csv": ("csv", "CSVSerializer"),
    "parquet": ("parquet", "ParquetSerializer"),
    "geoparquet": ("parquet", "GeoParquetSerializer"),
    "geopackage": ("geospatial", "GeoPackageSerializer"),
    "geojson": ("geospatial", "GeoJSONSerializer"),
    "json": ("json", "JSONSerializer"),
    "earthengine": ("earthengine", "EarthEngineSerializer"),
    "netcdf": ("xarray", "NetCDFSerializer"),
}


class _FileManagerConfig(dg.Resolvable, dg.Model):
    serializer: str | None = None
    serializer_options: dict[str, Any] = Field(default_factory=dict)

    def create_serializer(self) -> FileSerializer[Any, object] | None:
        if self.serializer is None:
            if self.serializer_options:
                msg = "serializer_options requires a serializer"
                raise ValueError(msg)
            return None

        if self.serializer not in _SERIALIZERS:
            msg = f"Unknown serializer {self.serializer!r}"
            raise ValueError(msg)
        module, name = _SERIALIZERS[self.serializer]
        constructor = getattr(
            import_module(f"cfc_dagster_utils.serializers.{module}"), name
        )
        return constructor(**self.serializer_options)


class _FileStorageComponent(dg.Component, dg.Resolvable, dg.Model):
    resource_key: str
    io_managers: dict[str, _FileManagerConfig] = Field(default_factory=dict)

    @abstractmethod
    def create_resource(self) -> dg.ConfigurableResource: ...

    def build_defs(self, context: dg.ComponentLoadContext) -> dg.Definitions:
        del context
        if self.resource_key in self.io_managers:
            msg = "resource_key must be different from every IO manager key"
            raise ValueError(msg)
        storage = self.create_resource()
        managers = {
            key: FileIOManager(
                file_storage_resource=storage, serializer=config.create_serializer()
            )
            for key, config in self.io_managers.items()
        }
        return dg.Definitions(resources={self.resource_key: storage, **managers})


def _resolve_file_mode(context: dg.ResolutionContext, value: int | str) -> int:
    """Allow quoted octal permissions as well as YAML integer literals."""
    mode = context.resolve_value(value, as_type=object)
    if type(mode) is int:
        return mode
    if isinstance(mode, str):
        return int(mode, 8)
    msg = "file_mode must be an integer or octal string"
    raise ValueError(msg)


class LocalFileStorageComponent(_FileStorageComponent):
    """Share one local directory between direct access and managed files."""

    root_directory: str
    file_mode: Annotated[
        int, dg.Resolver(_resolve_file_mode, model_field_type=StrictInt | str)
    ] = 0o600

    def create_resource(self) -> LocalFileStorageResource:
        return LocalFileStorageResource(
            root_directory=self.root_directory, file_mode=self.file_mode
        )
