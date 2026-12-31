import inspect
import runpy
import sys
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import dagster as dg
import pytest
from azure.core.exceptions import ClientAuthenticationError, ServiceRequestError
from dagster_azure.blob import (
    AzureBlobStorageDefaultCredential,
    AzureBlobStorageResource,
)

from cfc_dagster_utils.components.azure import AzureBlobFileStorageComponent
from cfc_dagster_utils.managers.file import FileIOManager
from cfc_dagster_utils.serializers.json import JSONSerializer
from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource
from tests.fake_azure import FakeAzure
from tests.storage_defs import load_storage_defs

_ACCOUNT = """
  account_url: "{{ env.AZURE_STORAGE_ACCOUNT_URL }}"
  credential:
    credential_type: default_azure_credential
"""
_COMPONENT = "cfc_dagster_utils.components.azure.AzureBlobFileStorageComponent"
_DATA = b"02"
_INPUT = "census/raw.txt"
_OUTPUT = "exports/value.json"


@pytest.fixture
def azure(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeAzure]:
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_URL", "https://storage.invalid")
    service = FakeAzure(monkeypatch)
    yield service
    service.assert_closed()


def _yaml_resources(tmp_path: Path, *, mixed: bool = False) -> dict[str, object]:
    source = f"""
type: {_COMPONENT}
attributes:
{_ACCOUNT}
  container: inputs
  blob_prefix: census
  cache_directory: {tmp_path / "input-cache"}
"""
    if mixed:
        source = f"""
type: cfc_dagster_utils.components.storage.LocalFileStorageComponent
attributes:
  root_directory: {tmp_path / "inputs"}
"""
    definitions = load_storage_defs(
        tmp_path,
        f"""{source}
  resource_key: sources
  io_managers:
    source_file: {{}}
    source_json: {{serializer: json}}
---
type: {_COMPONENT}
attributes:
{_ACCOUNT}
  resource_key: retained
  container: datasets
  blob_prefix: exports/
  cache_directory: {tmp_path / "output-cache"}
  io_managers:
    output_json: {{serializer: json}}
""",
    )
    assert not definitions.assets
    assert definitions.resources is not None
    return dict(definitions.resources)


def test_azure_loading_preserves_roots_without_access(
    azure: FakeAzure, tmp_path: Path
) -> None:
    resources = _yaml_resources(tmp_path)
    for key, container, prefix, cache in [
        ("sources", "inputs", "census", "input-cache"),
        ("retained", "datasets", "exports", "output-cache"),
    ]:
        storage = resources[key]
        assert isinstance(storage, AzureBlobFileStorageResource)
        account = storage.blob_storage_resource
        assert isinstance(account, AzureBlobStorageResource)
        assert account.account_url == "https://storage.invalid"
        assert isinstance(account.credential, AzureBlobStorageDefaultCredential)
        assert storage.container == container
        assert storage.blob_prefix == prefix
        assert storage.cache_directory == str(tmp_path / cache)
        assert not (tmp_path / cache).exists()
    for key, root in [
        ("source_file", "sources"),
        ("source_json", "sources"),
        ("output_json", "retained"),
    ]:
        manager = resources[key]
        assert isinstance(manager, FileIOManager)
        assert manager.file_storage_resource is resources[root]
    azure.credential.assert_not_called()
    azure.factory.assert_not_called()
    assert not azure.requests
    assert "download_policy" not in AzureBlobFileStorageComponent.model_fields


def test_missing_azure_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "dagster_azure.blob")
    monkeypatch.setitem(sys.modules, "dagster_azure", None)
    with pytest.raises(ImportError, match=r"cfc_dagster_utils\[azure\]"):
        runpy.run_path(inspect.getfile(AzureBlobFileStorageComponent))


def _python_resources(tmp_path: Path) -> dict[str, object]:
    account = AzureBlobStorageResource(
        account_url="https://storage.invalid",
        credential=AzureBlobStorageDefaultCredential(),
    )
    sources = AzureBlobFileStorageResource(
        blob_storage_resource=account,
        container="inputs",
        blob_prefix="census",
        cache_directory=tmp_path / "input-cache",
    )
    retained = AzureBlobFileStorageResource(
        blob_storage_resource=account,
        container="datasets",
        blob_prefix="exports",
        cache_directory=tmp_path / "output-cache",
    )
    return {
        "sources": sources,
        "retained": retained,
        "source_file": FileIOManager(file_storage_resource=sources),
        "output_json": FileIOManager(
            file_storage_resource=retained, serializer=JSONSerializer()
        ),
    }


_RAW = dg.AssetSpec(
    "raw",
    metadata={"relative_path": "raw.txt", "expected_sha256": sha256(_DATA).hexdigest()},
)


@dg.asset(
    ins={"raw": dg.AssetIn(input_manager_key="source_file")},
    io_manager_key="output_json",
)
def value(raw: Path) -> dict:
    return {"state": raw.read_text()}


@dg.asset(ins={"decoded": dg.AssetIn(key="value")})
def reader(decoded: dict, retained: AzureBlobFileStorageResource) -> str:
    assert retained.blob_exists("value.json")
    return decoded["state"]


@pytest.mark.parametrize("registration", ["python", "azure", "mixed"])
def test_equivalent_assets(azure: FakeAzure, tmp_path: Path, registration: str) -> None:
    mixed = registration == "mixed"
    resources = (
        _python_resources(tmp_path)
        if registration == "python"
        else _yaml_resources(tmp_path, mixed=mixed)
    )
    original = tmp_path / "inputs" / "raw.txt"
    if mixed:
        original.parent.mkdir()
        original.write_bytes(_DATA)
    else:
        azure.put(_INPUT, _DATA, container="inputs")
    resources["io_manager"] = dg.mem_io_manager
    assets = [_RAW, value, reader]
    written = dg.materialize(assets, selection=[value], resources=resources)
    data = b'{"state": "02"}'
    assert azure.get(_OUTPUT) == data
    assert azure.uploads == [_OUTPUT]
    assert written.asset_materializations_for_node("value")[0].metadata == {
        "relative_path": dg.MetadataValue.text("value.json"),
        "size_bytes": dg.MetadataValue.int(len(data)),
        "format": dg.MetadataValue.text("json"),
    }
    result = dg.materialize(assets, selection=[reader], resources=resources)
    assert result.output_for_node("reader") == "02"
    source_requests = [] if mixed else [_INPUT]
    assert azure.downloads == [*source_requests, _OUTPUT]
    assert azure.requests == [*source_requests, _OUTPUT, _OUTPUT, _OUTPUT]
    assert (
        original.read_bytes() if mixed else azure.get(_INPUT, container="inputs")
    ) == _DATA


@pytest.mark.parametrize("operation", ["access", "transfer", "checksum"])
def test_azure_failures_are_safe(
    azure: FakeAzure, tmp_path: Path, operation: str
) -> None:
    signed = "https://storage.invalid/item?sig=private"
    azure.put(_INPUT, _DATA, container="inputs")
    if operation == "access":
        azure.read_error = ClientAuthenticationError(signed)
        expected = ("read", "raw", "raw.txt", "access denied")
    elif operation == "transfer":
        azure.upload_error = ServiceRequestError(signed)
        expected = ("write", "value", "value.json", "network")
    else:
        azure.put(_INPUT, b"01", container="inputs")
        expected = ("read", "raw", "raw.txt", "expected_sha256")
    result = dg.materialize(
        [_RAW, value], resources=_yaml_resources(tmp_path), raise_on_error=False
    )
    failure = result.failure_data_for_node("value")
    assert failure is not None
    assert failure.error is not None
    error = failure.error.to_string()
    assert "AzureBlobFileStorageResource" in error
    assert all(part in error for part in expected)
    assert "private" not in error
    assert "storage.invalid" not in error


def test_invalid_options_fail_when_building_definitions(azure: FakeAzure) -> None:
    component = AzureBlobFileStorageComponent.resolve_from_yaml("""
resource_key: retained
account_url: https://storage.invalid
credential:
  credential_type: default_azure_credential
container: datasets
io_managers:
  output_json: {serializer: json, serializer_options: {index: true}}
""")
    with pytest.raises(TypeError, match="JSONSerializer"):
        dg.build_defs_for_component(component)
    azure.factory.assert_not_called()
