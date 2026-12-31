from unittest.mock import MagicMock, NonCallableMagicMock, call

import pandas as pd
import pytest

from cfc_dagster_utils.frames import FrameBatches


def _reader(*values: object) -> MagicMock:
    reader = MagicMock()
    reader.__iter__.side_effect = lambda: reader
    reader.__next__.side_effect = values
    return reader


@pytest.mark.parametrize("failure", ["producer", "writer"])
def test_each_attempt_opens_and_closes_one_iterator(failure: str) -> None:
    first = pd.DataFrame({"id": pd.Series(dtype="Int32")})
    second = pd.DataFrame({"id": pd.Series([1], dtype="Int32")})
    failed = _reader(first, OSError("producer failed"))
    retry = _reader(first, second)
    factory = MagicMock(side_effect=[failed, retry])
    output = FrameBatches(factory)

    def write() -> None:
        with output.open() as frames:
            assert next(frames) is first
            if failure == "writer":
                msg = "writer failed"
                raise OSError(msg)
            next(frames)

    with pytest.raises(OSError, match=failure):
        write()
    factory.assert_called_once_with()
    failed.close.assert_called_once_with()

    with output.open() as frames:
        assert next(frames) is first
        assert next(frames) is second
        assert next(frames, None) is None
    assert factory.call_args_list == [call(), call()]
    retry.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (NonCallableMagicMock(), "callable"),
        (MagicMock(return_value=[]), "iterator"),
        (MagicMock(return_value=iter([])), "close"),
    ],
)
def test_invalid_factory(factory: MagicMock, message: str) -> None:
    with pytest.raises(TypeError, match=message), FrameBatches(factory).open():
        pass


def test_close_must_be_callable() -> None:
    reader = _reader()
    reader.close = None
    with pytest.raises(TypeError, match="close"), FrameBatches(lambda: reader).open():
        pass


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ([], ValueError, "typed zero-row frame"),
        ([None], TypeError, "DataFrame"),
        ([pd.DataFrame(), None], TypeError, "DataFrame"),
    ],
)
def test_invalid_batches_close_producer(
    values: list[object], error: type[Exception], message: str
) -> None:
    reader = _reader(*values)
    with (
        pytest.raises(error, match=message),
        FrameBatches(lambda: reader).open() as frames,
    ):
        list(frames)
    reader.close.assert_called_once_with()
