"""Frame producers shared by database and file writers."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FrameBatches:
    """One output whose factory opens a fresh, closable frame iterator per attempt."""

    open_batches: Callable[[], Iterator[pd.DataFrame]]

    @contextmanager
    def open(self) -> Iterator[Iterator[pd.DataFrame]]:
        """Validate batches as they arrive and close the producer on every exit."""
        if not callable(self.open_batches):
            msg = "FrameBatches requires a callable factory"
            raise TypeError(msg)
        frames = self.open_batches()
        with ExitStack() as cleanup:
            close = getattr(frames, "close", None)
            if callable(close):
                cleanup.callback(close)
            if not isinstance(frames, Iterator) or iter(frames) is not frames:
                msg = "FrameBatches factory must return an iterator"
                raise TypeError(msg)
            if not callable(close):
                msg = "FrameBatches iterator requires a callable close()"
                raise TypeError(msg)
            yield _validated_frames(frames)


def _validated_frames(frames: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    completed = 0
    while True:
        try:
            frame = next(frames)
        except StopIteration:
            if completed:
                return
            msg = "Empty stream. Yield a typed zero-row frame to infer columns."
            raise ValueError(msg) from None
        except BaseException as error:
            error.add_note(f"Reading producer after {completed} completed batches")
            raise
        if not isinstance(frame, pd.DataFrame):
            msg = "FrameBatches must yield DataFrame objects"
            error = TypeError(msg)
            error.add_note(f"Validating batch {completed + 1}")
            raise error
        yield frame
        del frame
        completed += 1
