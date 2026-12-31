"""Single-layer GeoPackage and GeoJSON files for complete GeoDataFrames."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import ClassVar

import geopandas as gpd
import numpy as np
import pyogrio

from cfc_dagster_utils.serializers._candidate import validate_candidate

_LAYER = "features"


def _read(path: Path, driver: str) -> gpd.GeoDataFrame:
    # Pyogrio treats paths ending in .zip as archives. GeoPackage's empty
    # layer selector avoids that suffix. For GeoJSON pass the open file.
    if driver == "GeoJSON" and path.suffix == ".zip":
        with path.open("rb") as stream:
            frame = pyogrio.read_dataframe(stream, use_arrow=False)
    else:
        source = f"{driver}:{path.absolute()}"
        if driver == "GPKG" and path.suffix == ".zip":
            source += ":"
        frame = pyogrio.read_dataframe(source, use_arrow=False)
    if not isinstance(frame, gpd.GeoDataFrame):
        msg = f"Expected a spatial layer in {driver} file"
        raise TypeError(msg)
    return frame


def _write(value: gpd.GeoDataFrame, path: Path, driver: str, extension: str) -> None:
    if not isinstance(value, gpd.GeoDataFrame) or value.active_geometry_name is None:
        msg = f"{driver} output must be a GeoDataFrame with active geometry"
        raise TypeError(msg)
    if "geometry" in value.columns and value.active_geometry_name != "geometry":
        msg = "Reading this GeoDataFrame would overwrite its 'geometry' attribute"
        raise TypeError(msg)

    options = {}
    if driver == "GPKG":
        # Keep ordinary attributes named geom or fid out of GDAL's reserved
        # columns. GeoPackage field names are case insensitive.
        fields = {str(name).casefold() for name in value.columns}
        fid = "fid"
        while fid in fields:
            fid = f"_{fid}"
        options = {"GEOMETRY_NAME": str(value.active_geometry_name), "FID": fid}

    # GDAL recreates existing files. Copy into the candidate to keep the file
    # reserved by storage intact and isolate any transient driver sidecars.
    with TemporaryDirectory() as directory:
        dataset = Path(directory) / f"{_LAYER}{extension}"
        pyogrio.write_dataframe(
            value,
            dataset,
            driver=driver,
            layer=_LAYER,
            layer_options=options,
            promote_to_multi=False,
            use_arrow=False,
        )
        copyfile(dataset, path)
    validate_candidate(path)


def _validate_layer(value: gpd.GeoDataFrame, path: Path) -> None:
    info = pyogrio.read_info(f"GPKG:{path.absolute()}:{_LAYER}")
    attributes = value.dtypes.drop(value.active_geometry_name)
    # GeoPackage stores unsigned integers as signed and text as object.
    expected = ["i" if dtype.kind == "u" else dtype.kind for dtype in attributes]
    actual = [np.dtype(dtype).kind for dtype in info["dtypes"]]
    types = value.geometry.geom_type.dropna().unique()
    geometry_type = types[0] if len(types) == 1 else "Unknown"
    if geometry_type != "Unknown" and value.geometry.has_z.any():
        geometry_type += " Z"
    if (
        info["driver"] != "GPKG"
        or info["layer_name"] != _LAYER
        or list(info["fields"]) != list(attributes.index)
        or actual != expected
        or info["geometry_name"] != str(value.active_geometry_name)
        or info["geometry_type"] != geometry_type
    ):
        msg = "GeoPackage layer schema does not match the GeoDataFrame"
        raise ValueError(msg)


class GeoPackageSerializer:
    """Read the first spatial layer and write a single validated layer."""

    _format: ClassVar[str] = "geopackage"
    default_extension: ClassVar[str] = ".gpkg"

    def read(self, path: Path) -> gpd.GeoDataFrame:
        return _read(path, "GPKG")

    def write(self, value: gpd.GeoDataFrame, path: Path) -> None:
        _write(value, path, "GPKG", self.default_extension)
        _validate_layer(value, path)


class GeoJSONSerializer:
    """Read and write GeoJSON feature collections."""

    _format: ClassVar[str] = "geojson"
    default_extension: ClassVar[str] = ".geojson"

    def read(self, path: Path) -> gpd.GeoDataFrame:
        return _read(path, "GeoJSON")

    def write(self, value: gpd.GeoDataFrame, path: Path) -> None:
        _write(value, path, "GeoJSON", self.default_extension)
