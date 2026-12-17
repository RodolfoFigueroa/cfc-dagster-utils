import importlib
import inspect
import re
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import dagster as dg
import pytest
from dagster_azure.blob.resources import AzureBlobStorageResource

from cfc_dagster_utils.components.azure import AzureBlobInputComponent

SAMPLE_YAML = {
    "resource": """type: dagster_azure.AzureBlobStorageResourceComponent
attributes:
  account_url: "{{ env.AZURE_STORAGE_ACCOUNT_URL }}"
  credential:
    credential_type: default_azure_credential
  resource_key: azure_blob_storage
""",
    "stations": """type: cfc_dagster_utils.components.azure.AzureBlobInputComponent
attributes:
  key: inputs/stations
  container: reference
  blob: geography/stations.csv
  destination: data/stations.csv
""",
    "readings": """type: cfc_dagster_utils.components.azure.AzureBlobInputComponent
attributes:
  key: inputs/readings
  container: observations
  blob: incoming/readings/*.csv
  destination: data/readings.csv
""",
}
DEFAULT_KEY = "azure_blob_storage"
AZURE_MODULE = inspect.getfile(AzureBlobInputComponent)


def _sample_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resource_key: str,
) -> dg.ComponentTree:
    monkeypatch.syspath_prepend(str(tmp_path))
    module = tmp_path / f"defs_{resource_key}_{tmp_path.name}"
    module.mkdir()
    (module / "__init__.py").touch()
    for name, example in SAMPLE_YAML.items():
        directory = module / name
        directory.mkdir()
        block = example
        if resource_key != DEFAULT_KEY:
            block = block.replace(DEFAULT_KEY, resource_key)
            if name != "resource":
                block += f"  resource_key: {resource_key}\n"
        (directory / "defs.yaml").write_text(block)

    return dg.ComponentTree.from_module(importlib.import_module(module.name), tmp_path)


@pytest.mark.parametrize("resource_key", [DEFAULT_KEY, "other_account"])
def test_sample_tree_loads_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resource_key: str
) -> None:
    account = "https://placeholder.blob.core.windows.net"
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_URL", account)
    forbidden = Mock(side_effect=AssertionError("Unexpected Azure access"))
    monkeypatch.setattr(
        "dagster_azure.blob.resources.DefaultAzureCredential", forbidden
    )
    monkeypatch.setattr(AzureBlobStorageResource, "get_client", forbidden)
    monkeypatch.chdir(tmp_path.parent)
    tree = _sample_tree(tmp_path, monkeypatch, resource_key)
    before = set(tmp_path.rglob("*"))
    defs = tree.build_defs()
    dg.Definitions.validate_loadable(defs)
    assert set(tmp_path.rglob("*")) == before
    forbidden.assert_not_called()
    assert defs.resources
    assert set(defs.resources) == {resource_key}
    resource = defs.resources[resource_key]
    assert isinstance(resource, AzureBlobStorageResource)
    assert resource.account_url == account
    assert resource.credential.credential_type == "default_azure_credential"
    assets = defs.resolve_all_asset_specs()
    assert {spec.key for spec in assets} == {
        dg.AssetKey(["inputs", "stations"]),
        dg.AssetKey(["inputs", "readings"]),
    }
    for spec in assets:
        asset = defs.resolve_assets_def(spec.key)
        assert asset.is_materializable
        assert asset.keys == {spec.key}
        assert asset.op.required_resource_keys == {resource_key}


def _input(destination: str, key: str = "input_data") -> AzureBlobInputComponent:
    return AzureBlobInputComponent(
        key=dg.AssetKey.from_user_string(key),
        container="observations",
        blob="a literal * name",
        destination=destination,
    )


def test_distinct_op_names_and_sibling_paths(tmp_path: Path) -> None:
    context = replace(dg.ComponentTree.for_test().load_context, project_root=tmp_path)
    keys = ["a/b", "c/b", "a__b"]
    inputs = [_input(f"datos/estación {i}", key) for i, key in enumerate(keys)]
    assert inputs[0].download_policy == "if_changed"
    defs = dg.Definitions.merge(
        *(component.build_defs(context) for component in inputs),
        dg.Definitions(resources={DEFAULT_KEY: object()}),
    )
    dg.Definitions.validate_loadable(defs)
    assert len({defs.resolve_assets_def(item.key).op.name for item in inputs}) == len(
        keys
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [("a", "a"), ("a/b", "a"), ("a", "a/b")],
)
def test_destination_conflicts(tmp_path: Path, first: str, second: str) -> None:
    context = replace(dg.ComponentTree.for_test().load_context, project_root=tmp_path)
    _input(first).build_defs(context)
    with pytest.raises(ValueError, match=re.escape(str(tmp_path / second))):
        _input(second, "other").build_defs(context)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "destination",
    [
        "",
        " ",
        "/absolute",
        "C:file",
        "C:/file",
        "a/C:file",
        "a\\b",
        "a//b",
        "a/./b",
        "..",
        "a/../b",
        ".cfc-dagster-utils",
        ".cfc-dagster-utils/azure",
        ".cfc-dagster-utils/azure/state",
    ],
)
def test_unsafe_destination(destination: str) -> None:
    with pytest.raises(ValueError, match=r"destination|Destination"):
        _input(destination)


@pytest.mark.parametrize(
    "updates",
    [
        {"key": dg.AssetKey(" ")},
        {"container": " "},
        {"resource_key": ""},
        {"blob": " "},
        {"blob": None},
        {"download_policy": "if_missing"},
        {"download_policy": "unknown"},
        {"credential": "unexpected"},
    ],
)
def test_invalid_attributes(updates: dict[str, object]) -> None:
    attrs = dict(_input("data"))
    with pytest.raises(ValueError, match="validation error"):
        AzureBlobInputComponent.model_validate(attrs | updates)


def test_blob_input_schema() -> None:
    schema = AzureBlobInputComponent.model().model_json_schema()
    assert set(schema["required"]) == {"key", "container", "blob", "destination"}
    assert {"prefix", "verification_policy"}.isdisjoint(schema["properties"])
    assert schema["properties"]["download_policy"]["default"] == "if_changed"


@pytest.mark.parametrize(
    ("field", "value", "with_blob"),
    [
        ("prefix", "reports/", False),
        ("prefix", "reports/", True),
        ("verification_policy", "checksum", True),
        ("verification_policy", "metadata", True),
    ],
)
def test_removed_fields(field: str, value: str, *, with_blob: bool) -> None:
    attrs = dict(_input("data"))
    if not with_blob:
        del attrs["blob"]
    attrs[field] = value
    with pytest.raises(ValueError, match=rf"{field}\s+Extra inputs"):
        AzureBlobInputComponent.model_validate(attrs)
    attrs["key"] = "input_data"
    yaml = "\n".join(f"{name}: {attribute}" for name, attribute in attrs.items())
    with pytest.raises(ValueError, match=rf"{field} at .*\s+Extra inputs"):
        AzureBlobInputComponent.resolve_from_yaml(yaml)


@pytest.mark.parametrize("option", ["", 'blob: " "', "blob: a\ndownload_policy: never"])
def test_invalid_yaml(option: str) -> None:
    with pytest.raises(ValueError, match="validation error"):
        AzureBlobInputComponent.resolve_from_yaml(
            f"key: inputs/data\ncontainer: reference\ndestination: data/file\n{option}"
        )


@pytest.mark.parametrize("field", ["key", "container", "destination", "blob"])
def test_missing_required_attribute(field: str) -> None:
    attrs = dict(_input("data"))
    del attrs[field]
    with pytest.raises(ValueError, match="Field required"):
        AzureBlobInputComponent.model_validate(attrs)


@pytest.mark.parametrize("missing", ["azure", "azure.core", "dagster_azure"])
def test_missing_direct_dependency(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    if missing == "azure":
        monkeypatch.delitem(sys.modules, "azure.core", raising=False)
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match=r"cfc_dagster_utils\[azure\]"):
        runpy.run_path(AZURE_MODULE)


def test_broken_azure_import(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ModuleNotFoundError(name="transitive")
    monkeypatch.setattr(importlib, "import_module", Mock(side_effect=error))
    with pytest.raises(ModuleNotFoundError) as raised:
        runpy.run_path(AZURE_MODULE)
    assert raised.value is error


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Inputs/Data", "inputs/data"),
        ("Inputs/Data", "inputs/data/notes"),
        ("inputs/data/notes", "Inputs/Data"),
    ],
)
def test_case_insensitive_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str
) -> None:
    monkeypatch.setattr(
        "cfc_dagster_utils.components.azure.case_sensitive", lambda _: False
    )
    context = replace(dg.ComponentTree.for_test().load_context, project_root=tmp_path)
    _input(first).build_defs(context)
    with pytest.raises(ValueError, match="Overlapping"):
        _input(second, "other").build_defs(context)
    with pytest.raises(ValueError, match="reserved Azure state"):
        _input(".CFC-DAGSTER-UTILS/Azure/x").build_defs(context)
    _input("inputs/dataset", "sibling").build_defs(context)
    assert not list(tmp_path.iterdir())
