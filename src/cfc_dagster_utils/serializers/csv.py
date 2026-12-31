"""Read and write pandas DataFrames as delimited text."""

import csv
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype

from cfc_dagster_utils.serializers._candidate import validate_candidate

_Dtype = str | type | np.dtype | ExtensionDtype


def _validate_dtype(dtype: object) -> None:
    if not isinstance(dtype, _Dtype):
        msg = "dtype must specify pandas data types"
        raise TypeError(msg)
    # pandas CSV parsing does not accept NumPy time deltas, datetimes,
    # complex numbers or structured records as a dtype.
    if pd.api.types.pandas_dtype(dtype).kind in "mMcV":
        msg = f"Unsupported CSV dtype {dtype!r}"
        raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class CSVSerializer:
    """Apply delimiter and encoding both ways, dtype and index_col only on read."""

    _format: ClassVar[str] = "csv"
    default_extension: ClassVar[str] = ".csv"

    delimiter: str = ","
    encoding: str = "utf-8"
    dtype: _Dtype | Mapping[Hashable, _Dtype] | None = None
    index: bool = False
    index_col: str | int | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.delimiter, str)
            or len(self.delimiter) != 1
            or self.delimiter in '\r\n\0"'
        ):
            msg = "delimiter must be a single non-quote, non-newline CSV separator"
            raise ValueError(msg)
        try:
            self.delimiter.encode(self.encoding)
        except (LookupError, TypeError, UnicodeError) as error:
            msg = f"Invalid CSV encoding {self.encoding!r} for this delimiter"
            raise ValueError(msg) from error
        if not isinstance(self.index, bool):
            msg = "index must be a boolean"
            raise TypeError(msg)
        if self.index_col is not None and not (
            isinstance(self.index_col, str)
            or (type(self.index_col) is int and self.index_col >= 0)
        ):
            msg = "index_col must be a column name, nonnegative position or None"
            raise ValueError(msg)
        if isinstance(self.dtype, Mapping):
            for dtype in self.dtype.values():
                _validate_dtype(dtype)
        elif self.dtype is not None:
            _validate_dtype(self.dtype)

    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(
            path,
            delimiter=self.delimiter,
            encoding=self.encoding,
            dtype=self.dtype,
            index_col=self.index_col,
            compression=None,
        )

    def write(self, value: pd.DataFrame, path: Path) -> None:
        if not isinstance(value, pd.DataFrame):
            msg = "CSV output must be a pandas DataFrame"
            raise TypeError(msg)
        value.to_csv(
            path,
            sep=self.delimiter,
            encoding=self.encoding,
            index=self.index,
            compression=None,
        )
        validate_candidate(path)
        names = list(value.index.names) if self.index else []
        names.extend(value.columns)
        expected = ["" if name is None else str(name) for name in names]
        with path.open(encoding=self.encoding, newline="") as stream:
            header = next(
                csv.reader(stream, delimiter=self.delimiter, strict=True), None
            )
        if not header or header != expected:
            msg = "CSV header does not match expected output columns"
            raise ValueError(msg)
