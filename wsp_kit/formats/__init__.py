"""Dataset / log format adapters -> (list[Episode], Layout). Use `load_dataset(path, fmt=None, **kw)`."""
from __future__ import annotations
import pathlib


def detect(path):
    p = pathlib.Path(path)
    if (p / "meta" / "info.json").exists():
        return "lerobot"
    if (p / "episodes.jsonl").exists():
        return "native"
    if p.suffix in (".hdf5", ".h5") or any(p.glob("*.hdf5")):
        return "hdf5"
    if (p / "metadata.yaml").exists():
        return "rosbag2"
    raise ValueError(f"cannot detect the format of {path} (lerobot | native | hdf5 | rosbag2)")


def load_dataset(path, fmt=None, **kw):
    fmt = fmt or detect(path)
    if fmt == "lerobot":
        from .lerobot import load
    elif fmt == "hdf5":
        from .hdf5_aloha import load
    elif fmt == "native":
        from .native import load
    elif fmt == "rosbag2":
        from .rosbag2 import load
    else:
        raise ValueError(fmt)
    return load(path, **kw)
