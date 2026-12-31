import importlib
import importlib.util
import os
import re

import pytest

from cfc_dagster_utils._optional import raise_optional_dependency_error

EXTRAS_ENV_VAR = "CFC_TEST_EXTRAS"
DEPENDENCY_MODULES = {
    "azure": ("dagster_azure",),
    "dagster": ("dagster",),
    "dvc": ("dvc",),
    "earthengine": ("ee",),
    "parquet": ("pyarrow",),
    "postgres": ("geoalchemy2", "psycopg"),
    "xarray": ("xarray", "netCDF4"),
}
OPTIONAL_MODULES = {
    "cfc_dagster_utils.components.storage": "dagster",
    "cfc_dagster_utils.components.azure": "azure",
    "cfc_dagster_utils.storage.azure": "azure",
    "cfc_dagster_utils.partitions": "dagster",
    "cfc_dagster_utils.resources": "postgres",
    "cfc_dagster_utils.managers.file": "dagster",
    "cfc_dagster_utils.serializers.earthengine": "earthengine",
    "cfc_dagster_utils.serializers.parquet": "parquet",
    "cfc_dagster_utils.serializers.xarray": "xarray",
    "cfc_dagster_utils.managers.postgres": "postgres",
    "cfc_dagster_utils.components.dvc": "dvc",
    "cfc_dagster_utils.components.postgres": "postgres",
}
PUBLIC_CLASSES = {
    "components.storage": ("LocalFileStorageComponent",),
    "components.azure": ("AzureBlobFileStorageComponent",),
    "frames": ("FrameBatches",),
    "managers.file": ("FileIOManager",),
    "managers.postgres": ("PostgresIOManager",),
    "serializers": ("FileSerializer",),
    "serializers.csv": ("CSVSerializer",),
    "serializers.earthengine": ("EarthEngineSerializer",),
    "serializers.geospatial": ("GeoPackageSerializer", "GeoJSONSerializer"),
    "serializers.json": ("JSONSerializer",),
    "serializers.parquet": ("ParquetSerializer", "GeoParquetSerializer"),
    "serializers.xarray": ("NetCDFSerializer",),
    "storage": ("LocalFileStorageResource",),
    "storage.azure": ("AzureBlobFileStorageResource",),
}


def _available_extras() -> set[str]:
    requested = os.environ.get(EXTRAS_ENV_VAR)
    if requested is None:
        return {
            extra
            for extra, modules in DEPENDENCY_MODULES.items()
            if all(importlib.util.find_spec(module) is not None for module in modules)
        }

    available = set(filter(None, requested.split(",")))
    if available & {"azure", "dvc", "earthengine", "parquet", "postgres", "xarray"}:
        available.add("dagster")
    return available


def test_base_imports_do_not_require_extras() -> None:
    for module in (
        "cfc_dagster_utils",
        "cfc_dagster_utils.components",
        "cfc_dagster_utils.frames",
        "cfc_dagster_utils.managers",
        "cfc_dagster_utils.serializers",
        "cfc_dagster_utils.serializers.csv",
        "cfc_dagster_utils.serializers.geospatial",
        "cfc_dagster_utils.serializers.json",
        "cfc_dagster_utils.storage",
        "cfc_dagster_utils.types",
        "cfc_dagster_utils.utils",
    ):
        assert importlib.import_module(module) is not None


def test_public_imports() -> None:
    exceptions = importlib.import_module("cfc_dagster_utils.exceptions")
    assert issubclass(exceptions.FileIntegrityError, OSError)
    assert issubclass(exceptions.UnconfirmedWriteError, OSError)
    available = _available_extras()
    for suffix, names in PUBLIC_CLASSES.items():
        module = f"cfc_dagster_utils.{suffix}"
        extra = OPTIONAL_MODULES.get(module)
        if extra and extra not in available:
            continue
        namespace = importlib.import_module(module)
        if suffix == "storage" and "dagster" not in available:
            with pytest.raises(ImportError, match=r"cfc_dagster_utils\[dagster\]"):
                _ = namespace.LocalFileStorageResource
            continue
        for name in names:
            assert isinstance(getattr(namespace, name), type)


def test_legacy_imports_are_removed() -> None:
    for name in ("dataframe", "earthengine", "geodataframe", "json", "xarray"):
        assert importlib.util.find_spec(f"cfc_dagster_utils.managers.{name}") is None

    legacy = {
        "PathResource",
        "_BaseFileManager",
        "DataFrameEngine",
        "DataFrameFileManager",
        "GeoDataFrameFileManager",
        "EarthEngineManager",
        "DataArrayFileManager",
        "JSONManager",
        "AzureBlobInputComponent",
    }
    available = _available_extras()
    modules = [
        "cfc_dagster_utils",
        "cfc_dagster_utils.components",
        "cfc_dagster_utils.managers",
        "cfc_dagster_utils.storage",
        "cfc_dagster_utils.serializers",
    ]
    modules.extend(
        name for name, extra in OPTIONAL_MODULES.items() if extra in available
    )
    for module in modules:
        namespace = importlib.import_module(module)
        if module == "cfc_dagster_utils.managers.postgres":
            assert not hasattr(namespace, "FrameBatches")
        for name in legacy:
            assert not hasattr(namespace, name)


def test_matrix_environment_contains_only_expected_optional_dependencies() -> None:
    if os.environ.get(EXTRAS_ENV_VAR) is None:
        pytest.skip("Exact dependency assertions only apply to isolated matrix runs")

    available = _available_extras()
    for extra, modules in DEPENDENCY_MODULES.items():
        for module in modules:
            assert (importlib.util.find_spec(module) is not None) is (
                extra in available
            )
            if extra in available:
                assert importlib.import_module(module) is not None


@pytest.mark.parametrize(("module", "extra"), OPTIONAL_MODULES.items())
def test_optional_module_import(module: str, extra: str) -> None:
    if extra in _available_extras():
        assert importlib.import_module(module) is not None
        return

    install_command = f"pip install 'cfc_dagster_utils[{extra}]'"
    with pytest.raises(ImportError, match=re.escape(install_command)):
        importlib.import_module(module)


def test_direct_missing_dependency_has_actionable_error() -> None:
    error = ModuleNotFoundError("No module named 'example'", name="example")

    with pytest.raises(
        ImportError, match=re.escape("pip install 'cfc_dagster_utils[example]'")
    ) as raised:
        raise_optional_dependency_error(
            error,
            import_name="example",
            dependency_name="example-package",
            extra="example",
        )

    assert raised.value.__cause__ is error


def test_transitive_missing_dependency_is_not_hidden() -> None:
    error = ModuleNotFoundError("No module named 'transitive'", name="transitive")

    with pytest.raises(ModuleNotFoundError) as raised:
        raise_optional_dependency_error(
            error,
            import_name="example",
            dependency_name="example-package",
            extra="example",
        )

    assert raised.value is error
