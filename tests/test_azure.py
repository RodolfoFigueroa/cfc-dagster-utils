import inspect
import runpy
import sys

import pytest

from cfc_dagster_utils.storage.azure import AzureBlobFileStorageResource

AZURE_MODULE = inspect.getfile(AzureBlobFileStorageResource)


@pytest.mark.parametrize("missing", ["azure", "azure.core", "dagster_azure"])
def test_missing_direct_dependency(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    for module in list(sys.modules):
        if module.startswith(f"{missing}."):
            monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match=r"cfc_dagster_utils\[azure\]"):
        runpy.run_path(AZURE_MODULE)


def test_broken_azure_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "azure.storage.blob", None)
    with pytest.raises(ModuleNotFoundError, match=r"azure\.storage\.blob"):
        runpy.run_path(AZURE_MODULE)
