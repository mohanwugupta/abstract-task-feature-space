"""Content-addressed snapshots and exclusive execution locks."""

from contextlib import contextmanager
import fcntl
from pathlib import Path
from ..io import canonical, digest


def freeze(path, value):
    path = Path(path)
    data = canonical(value) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != data:
            raise ValueError(
                f"Immutable artifact differs: {path}; use a new run/version"
            )
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(data)
    return digest(value)


@contextmanager
def exclusive(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    with (Path(directory) / "execution.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process owns this study run") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
