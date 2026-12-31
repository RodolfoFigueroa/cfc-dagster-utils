class FileIntegrityError(OSError):
    """A file failed an expected size or checksum check."""


class UnconfirmedWriteError(OSError):
    """Azure may have committed a write, but its contents could not be confirmed."""
