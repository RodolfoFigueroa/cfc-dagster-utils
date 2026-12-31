from pathlib import Path, PureWindowsPath


def validate_relative_path(location: str | Path) -> None:
    """Reject unsafe components before joining or normalizing a storage location."""
    name = location.as_posix() if isinstance(location, Path) else location
    if (
        not isinstance(name, str)
        or not name.strip()
        or "\\" in name
        or "\x00" in name
        or any(
            part in {"", ".", ".."} or PureWindowsPath(part).drive
            for part in name.split("/")
        )
    ):
        msg = "Expected a safe relative file path"
        raise ValueError(msg)
