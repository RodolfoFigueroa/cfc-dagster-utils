"""Execute the same population assets with manager-only and component resources."""

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import dagster as dg
import pandas as pd
import pytest
from azure.core.exceptions import ServiceRequestError

from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.csv import CSVSerializer
from cfc_dagster_utils.serializers.parquet import (
    GeoParquetSerializer,
    ParquetSerializer,
)
from cfc_dagster_utils.storage import LocalFileStorageResource
from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource
from tests.fake_azure import FakeAzure
from tests.storage_defs import load_storage_defs

_RAW = "2020/population.csv"
_DATA = b"state_code,population\n02,10\n01,9\n02,5\n"
_EXPORT = "exports/population.csv"
_TOTALS = b"state_code,population\n01,9\n02,15\n"
_SOURCE = dg.AssetSpec("raw_population", metadata={"relative_path": _RAW})


@pytest.fixture
def azure(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeAzure]:
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_URL", "https://storage.invalid")
    service = FakeAzure(monkeypatch)
    yield service
    service.assert_closed()


@dg.asset(
    ins={"csv": dg.AssetIn(key=_SOURCE.key, input_manager_key="source_file")},
    io_manager_key="parquet",
)
def population(csv: Path) -> pd.DataFrame:
    return pd.read_csv(csv, dtype={"state_code": "string"})


@dg.asset(io_manager_key="parquet")
def population_by_state(population: pd.DataFrame) -> pd.DataFrame:
    return population.groupby("state_code", as_index=False).agg(
        population=("population", "sum")
    )


@dg.asset(io_manager_key="csv_export", metadata={"relative_path": _EXPORT})
def population_export(population_by_state: pd.DataFrame) -> pd.DataFrame:
    return population_by_state


def _yaml_root(directory: Path, key: str, container: str, *, remote: bool) -> str:
    if remote:
        return f"""
type: cfc_dagster_utils.components.azure.AzureBlobFileStorageComponent
attributes:
  resource_key: {key}
  account_url: "{{{{ env.AZURE_STORAGE_ACCOUNT_URL }}}}"
  credential: {{credential_type: default_azure_credential}}
  container: {container}
  blob_prefix: census
  cache_directory: {directory / "cache" / container}
"""
    return f"""
type: cfc_dagster_utils.components.storage.LocalFileStorageComponent
attributes:
  resource_key: {key}
  root_directory: {directory / container}
"""


def _resources(
    directory: Path, azure: FakeAzure, backend: str, registration: str
) -> dict[str, object]:
    if registration == "yaml":
        definitions = load_storage_defs(
            directory,
            f"""
{_yaml_root(directory, "sources", "inputs", remote=backend == "azure")}
  io_managers:
    source_file: {{}}
---
{_yaml_root(directory, "retained", "datasets", remote=backend != "local")}
  io_managers:
    csv_export: {{serializer: csv}}
    parquet: {{serializer: parquet}}
    geoparquet:
      serializer: geoparquet
      serializer_options: {{index: true}}
""",
        )
        assert definitions.resources is not None
        resources = dict(definitions.resources)
        assert resources["source_file"].file_storage_resource is resources["sources"]
        retained = resources["retained"]
    else:
        sources = LocalFileStorageResource(root_directory=directory / "inputs")
        retained = LocalFileStorageResource(root_directory=directory / "datasets")
        if backend == "azure":
            sources = azure.storage(
                directory / "cache/inputs", container="inputs", blob_prefix="census"
            )
        if backend != "local":
            retained = azure.storage(directory / "cache/datasets", blob_prefix="census")
        resources = {
            "source_file": FileIOManager(file_storage_resource=sources),
            "csv_export": FileIOManager(
                file_storage_resource=retained, serializer=CSVSerializer()
            ),
            "parquet": FileIOManager(
                file_storage_resource=retained, serializer=ParquetSerializer()
            ),
            "geoparquet": FileIOManager(
                file_storage_resource=retained,
                serializer=GeoParquetSerializer(index=True),
            ),
        }
    source = resources["source_file"]
    assert isinstance(source, FileIOManager)
    assert source.serializer is None
    for key, serializer in (
        ("csv_export", CSVSerializer()),
        ("parquet", ParquetSerializer()),
        ("geoparquet", GeoParquetSerializer(index=True)),
    ):
        manager = resources[key]
        assert isinstance(manager, FileIOManager)
        assert manager.file_storage_resource is retained
        assert manager.serializer == serializer
    return resources


@pytest.mark.parametrize("registration", ["python", "yaml"])
@pytest.mark.parametrize("backend", ["local", "azure", "mixed"])
def test_managed_population(
    tmp_path: Path, azure: FakeAzure, registration: str, backend: str
) -> None:
    resources = _resources(tmp_path, azure, backend, registration)
    assets = [_SOURCE, population, population_by_state, population_export]
    dg.Definitions.validate_loadable(dg.Definitions(assets=assets, resources=resources))
    azure.factory.assert_not_called()
    original = tmp_path / "inputs" / _RAW
    if backend == "azure":
        azure.put(f"census/{_RAW}", _DATA, container="inputs")
    else:
        original.parent.mkdir(parents=True)
        original.write_bytes(_DATA)
    result = dg.materialize(assets, resources=resources)
    if backend == "local":
        data = (tmp_path / "datasets/population.parquet").read_bytes()
        assert (tmp_path / "datasets" / _EXPORT).read_bytes() == _TOTALS
        assert not azure.requests
    else:
        data = azure.get("census/population.parquet")
        assert azure.get(f"census/{_EXPORT}") == _TOTALS
        assert azure.uploads == [
            "census/population.parquet",
            "census/population_by_state.parquet",
            f"census/{_EXPORT}",
        ]
        inputs = [f"census/{_RAW}"] if backend == "azure" else []
        assert azure.downloads == [*inputs, *azure.uploads[:2]]
    assert result.asset_materializations_for_node("population")[0].metadata == {
        "relative_path": dg.MetadataValue.text("population.parquet"),
        "size_bytes": dg.MetadataValue.int(len(data)),
        "format": dg.MetadataValue.text("parquet"),
        "row_count": dg.MetadataValue.int(3),
    }
    pd.testing.assert_frame_equal(
        pd.read_parquet(BytesIO(data)),
        pd.read_csv(BytesIO(_DATA), dtype={"state_code": "string"}),
    )


def test_partitioned_population(tmp_path: Path, azure: FakeAzure) -> None:
    states = dg.StaticPartitionsDefinition(["01", "02", "03"])
    raw = dg.AssetSpec(
        "raw_population",
        partitions_def=states,
        metadata={"relative_path": "2020/ITER_{partition_key}CSV20.csv"},
    )

    @dg.asset(
        name="population",
        partitions_def=states,
        ins={"csv": dg.AssetIn(key=raw.key, input_manager_key="source_file")},
        io_manager_key="parquet",
        metadata={"relative_path": "population/state_{partition_key}.parquet"},
    )
    def state_population(csv: Path) -> pd.DataFrame:
        return pd.read_csv(csv, dtype={"state_code": "string"})

    @dg.asset(
        ins={"population": dg.AssetIn(metadata={"load_by_partition": True})},
        io_manager_key="parquet",
    )
    def national_population(population: dict[str, pd.DataFrame]) -> pd.DataFrame:
        assert set(population) == {"01", "02", "03"}
        return pd.concat(population.values(), ignore_index=True)

    assets = [raw, state_population, national_population]
    azure.put(
        "census/2020/ITER_02CSV20.csv",
        b"state_code,population\n02,15\n",
        container="inputs",
    )
    dg.materialize(
        assets,
        selection=[state_population],
        partition_key="02",
        resources=_resources(tmp_path, azure, "azure", "python"),
    )
    assert azure.requests == [
        "census/2020/ITER_02CSV20.csv",
        "census/population/state_02.parquet",
    ]
    for key in ("01", "03"):
        frame = pd.DataFrame(
            {"state_code": pd.Series([key], dtype="string"), "population": [9]}
        )
        azure.put(
            f"census/population/state_{key}.parquet", frame.to_parquet(index=False)
        )
    dg.materialize(
        assets,
        selection=[national_population],
        resources=_resources(tmp_path / "new-worker", azure, "azure", "yaml"),
    )
    assert sorted(azure.downloads[1:]) == [
        f"census/population/state_{key}.parquet" for key in ("01", "02", "03")
    ]
    national = pd.read_parquet(BytesIO(azure.get("census/national_population.parquet")))
    assert national.sort_values("state_code").to_dict("list") == {
        "state_code": ["01", "02", "03"],
        "population": [9, 15, 9],
    }


@dg.asset(deps=[_SOURCE])
def population_available(sources: AzureBlobFileStorageResource) -> bool:
    return sources.blob_exists(_RAW)


@dg.asset(name="population", deps=[_SOURCE], io_manager_key="parquet")
def direct_population(sources: AzureBlobFileStorageResource) -> pd.DataFrame:
    return pd.read_csv(sources.download_to_cache(_RAW), dtype={"state_code": "string"})


@dg.asset(name="population_export")
def publish(
    population_by_state: pd.DataFrame,
    local: LocalFileStorageResource,
    blobs: AzureBlobFileStorageResource,
) -> dg.MaterializeResult:
    destination = Path(_EXPORT)
    source = local.resolve_path(destination)
    with local.atomic_write(destination) as candidate:
        population_by_state.to_csv(candidate, index=False)
    blobs.upload_file(source_path=source, blob_name=_EXPORT)
    return dg.MaterializeResult()


def test_direct_operations(tmp_path: Path, azure: FakeAzure) -> None:
    local = LocalFileStorageResource(root_directory=tmp_path)
    resources = {
        "local": local,
        "sources": azure.storage(
            tmp_path / "cache", container="inputs", blob_prefix="census"
        ),
        "blobs": azure.storage(tmp_path / "cache", blob_prefix="census"),
        "parquet": FileIOManager(
            file_storage_resource=local, serializer=ParquetSerializer()
        ),
        "io_manager": dg.mem_io_manager,
    }
    azure.put(f"census/{_RAW}", _DATA, container="inputs")
    assets = [
        _SOURCE,
        population_available,
        direct_population,
        population_by_state,
        publish,
    ]
    check = dg.materialize(
        assets, resources=resources, selection=[population_available]
    )
    assert check.output_for_node("population_available") is True
    assert not azure.downloads
    azure.put(f"census/{_EXPORT}", b"previous")
    azure.upload_error = ServiceRequestError("offline")
    result = dg.materialize(
        assets,
        resources=resources,
        selection=[direct_population, population_by_state, publish],
        raise_on_error=False,
    )
    assert result.failure_data_for_node("population_export") is not None
    assert (tmp_path / _EXPORT).read_bytes() == _TOTALS
    assert azure.get(f"census/{_EXPORT}") == b"previous"
    azure.upload_error = None
    assert dg.materialize(assets, resources=resources, selection=[publish]).success
    assert (
        azure.get(f"census/{_EXPORT}") == (tmp_path / _EXPORT).read_bytes() == _TOTALS
    )
    assert azure.downloads == [f"census/{_RAW}"]
