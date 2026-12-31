from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cfc_dagster_utils.storage._local import LocalFileStorageResource

__all__ = ["LocalFileStorageResource"]


def __getattr__(name: str) -> object:
    # Each backend reports its own installation extra when Dagster is absent.
    if name == "LocalFileStorageResource":
        return import_module("._local", __name__).LocalFileStorageResource
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
