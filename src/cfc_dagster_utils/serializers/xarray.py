"""Read and write a single xarray DataArray in NetCDF format."""

from importlib import import_module
from pathlib import Path
from typing import ClassVar

from cfc_dagster_utils._optional import raise_optional_dependency_error
from cfc_dagster_utils.serializers._candidate import validate_candidate

try:
    import xarray as xr
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="xarray",
        dependency_name="xarray",
        extra="xarray",
    )

try:
    import_module("netCDF4")
except ModuleNotFoundError as error:
    raise_optional_dependency_error(
        error,
        import_name="netCDF4",
        dependency_name="netCDF4",
        extra="xarray",
    )


class NetCDFSerializer:
    """Store a DataArray and check its metadata before publication."""

    _format: ClassVar[str] = "netcdf"
    default_extension: ClassVar[str] = ".nc"

    def read(self, path: Path) -> xr.DataArray:
        return xr.load_dataarray(path, engine="netcdf4")

    def write(self, value: xr.DataArray, path: Path) -> None:
        if not isinstance(value, xr.DataArray):
            msg = "NetCDF output must be an xarray.DataArray"
            raise TypeError(msg)
        value.to_netcdf(path, engine="netcdf4")
        validate_candidate(path)
        # Avoid loading coordinate arrays to build indexes during validation.
        with xr.open_dataset(
            path, engine="netcdf4", create_default_indexes=False
        ) as ds:
            if len(ds.data_vars) != 1:
                msg = "Expected a single NetCDF data variable"
                raise ValueError(msg)
            (candidate,) = ds.data_vars.values()
            if candidate.dims != value.dims or candidate.shape != value.shape:
                msg = "NetCDF candidate dimensions differ from the input"
                raise ValueError(msg)
            if candidate.dtype != value.dtype:
                msg = "NetCDF candidate dtype differs from the input"
                raise ValueError(msg)
