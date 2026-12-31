"""Run optional-dependency tests in isolated uv environments."""

import logging
import os
import shutil
import subprocess
from pathlib import Path

LOGGER = logging.getLogger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = "tests/test_optional_dependencies.py"
EXTRAS_ENV_VAR = "CFC_TEST_EXTRAS"
MATRIX = (
    ("base", ()),
    ("azure", ("azure",)),
    ("dagster", ("dagster",)),
    ("dvc", ("dvc",)),
    ("earthengine", ("earthengine",)),
    ("parquet", ("parquet",)),
    ("postgres", ("postgres",)),
    ("xarray", ("xarray",)),
    ("azure-parquet", ("azure", "parquet")),
    ("dagster-earthengine", ("dagster", "earthengine")),
    ("dagster-xarray", ("dagster", "xarray")),
    ("earthengine-xarray", ("earthengine", "xarray")),
    (
        "all",
        ("azure", "dagster", "dvc", "earthengine", "parquet", "postgres", "xarray"),
    ),
)


def _run_combination(uv: str, name: str, extras: tuple[str, ...]) -> bool:
    environment = os.environ.copy()
    environment[EXTRAS_ENV_VAR] = ",".join(extras)

    command = [
        uv,
        "run",
        "--isolated",
        "--locked",
        "--no-dev",
        "--with",
        "pytest",
    ]
    for extra in extras:
        command.extend(("--extra", extra))
    command.extend(("python", "-m", "pytest", TEST_PATH))
    if "dagster" in extras:
        command.extend(("tests/test_local_storage.py", "tests/test_file_managers.py"))
    if "azure" in extras:
        command.extend(
            ("tests/test_azure_storage_component.py", "tests/test_managed_azure.py")
        )
    if "earthengine" in extras:
        command.append("tests/test_earthengine_serializer.py")
    if "parquet" in extras:
        command.extend(
            (
                "tests/test_parquet_serializer.py",
                "tests/test_geoparquet_serializer.py",
                "tests/test_parquet_batches.py",
                "tests/test_asset_partitions.py",
            )
        )
        if "azure" in extras:
            command.extend(
                (
                    "tests/test_geoparquet_batches.py",
                    "tests/test_storage_examples.py",
                    "tests/test_azure_parquet.py",
                )
            )
    if "xarray" in extras:
        command.append("tests/test_netcdf_serializer.py")

    LOGGER.info("Running optional-dependency combination: %s", name)
    result = subprocess.run(  # noqa: S603 - arguments are generated internally.
        command,
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
    )
    return result.returncode == 0


def main() -> int:
    """Run every optional-dependency combination and report a summary."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    uv = shutil.which("uv")
    if uv is None:
        LOGGER.error("uv is required to run the optional-dependency matrix")
        return 2

    failed = [name for name, extras in MATRIX if not _run_combination(uv, name, extras)]
    if failed:
        LOGGER.error("Failed combinations: %s", ", ".join(failed))
        return 1

    LOGGER.info("All %d optional-dependency combinations passed", len(MATRIX))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
