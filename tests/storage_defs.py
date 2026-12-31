from pathlib import Path
from types import ModuleType

import dagster as dg


def load_storage_defs(tmp_path: Path, yaml: str) -> dg.Definitions:
    """Load the component declarations from a temporary namespace package."""
    directory = tmp_path / "defs" / "storage"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "defs.yaml").write_text(yaml, encoding="utf-8")
    module = ModuleType("defs")
    module.__file__ = None
    module.__path__ = [str(directory.parent)]
    return dg.ComponentTree.from_module(module, tmp_path).build_defs()
