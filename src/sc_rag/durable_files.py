"""Order file durability before SQLite references become visible."""

import os
from pathlib import Path


def sync_file(path):
    path = Path(path)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    for directory in (path.parent, path.parent.parent):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
