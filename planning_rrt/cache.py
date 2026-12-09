"""Keyed files under planning_rrt/cache/. A file is read only if its key
(a hash of everything the content depends on) is the one asked for."""
import hashlib
import os
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent / 'cache'


def digest(*parts):
    """In: bytes or text pieces. Out: sha256 of all of them, as text."""
    h = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else str(part).encode()
        h.update(len(data).to_bytes(8, 'little'))
        h.update(data)
    return h.hexdigest()


def file_path(folder, kind, key):
    """In: folder, kind of content, key. Out: path of its file."""
    return Path(folder) / f'{kind}_{key[:20]}.npz'


def load(folder, kind, key):
    """In: folder (None = no disk), kind, key. Out: dict of arrays, or
    None if there is no file, it cannot be read, or its key differs."""
    if folder is None or not file_path(folder, kind, key).is_file():
        return None
    try:
        with np.load(file_path(folder, kind, key), allow_pickle=False) as f:
            data = {name: f[name] for name in f.files}
    except (OSError, ValueError):
        return None
    if str(data.pop('key', '')) != key:
        return None
    return data


def save(folder, kind, key, **arrays):
    """In: folder (None = no disk), kind, key, arrays. Writes the file
    (to a temporary name first, so a reader never sees half a file)."""
    if folder is None:
        return
    Path(folder).mkdir(parents=True, exist_ok=True)
    path = file_path(folder, kind, key)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f, key=key, **arrays)
    os.replace(temporary, path)
