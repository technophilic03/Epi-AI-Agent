"""Read and atomically populate shared public CDC variable listings."""
from __future__ import annotations

from collections.abc import Callable
import fcntl
import os
from pathlib import Path
import pickle
import pickletools
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import ModuleType
from typing import TypeGuard

import pandas as pd


_REQUIRED = {"variable", "description", "file", "file_description", "cycle", "component"}


def _valid(frame: object, cycle: str, component: str) -> TypeGuard[pd.DataFrame]:
    return (
        isinstance(frame, pd.DataFrame)
        and not frame.empty
        and frame.columns.is_unique
        and _REQUIRED.issubset(frame.columns)
        and frame["cycle"].eq(cycle).fillna(False).all()
        and frame["component"].eq(component).fillna(False).all()
    )


def _read_cached(path: Path) -> object:
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return None

    with stream:
        try:
            return pd.read_pickle(stream)
        except (EOFError, pickle.UnpicklingError):
            return None
        except UnicodeDecodeError:
            # Inspect the pickle's encoded strings without restoring objects.
            stream.seek(0)
            try:
                for _ in pickletools.genops(stream):
                    pass
            except UnicodeDecodeError:
                return None
            except ValueError:
                pass
            raise
        except OverflowError as error:
            if not str(error).startswith("FRAME length exceeds system's maximum of "):
                raise
            return None
        except ValueError as error:
            if not str(error).startswith("unsupported pickle protocol:"):
                raise
            return None


def _publish(frame: pd.DataFrame, path: Path) -> None:
    pending_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
            pending_path = Path(pending.name)
            pickle.dump(frame, pending, protocol=pickle.HIGHEST_PROTOCOL)
            pending.flush()
            os.fsync(pending.fileno())
        os.replace(pending_path, path)
        pending_path = None
    finally:
        if pending_path is not None:
            pending_path.unlink(missing_ok=True)


def variable_list(
    cycle: str, component: str, *, cache: Path, load_catalog: Callable[[], ModuleType],
) -> pd.DataFrame:
    """Return a validated listing for a cycle and component checked by the facade."""
    path = cache / "listings" / f"vars_{cycle}_{component}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lockfile inode stable across processes, including when replacing the listing.
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frame = _read_cached(path)
        if _valid(frame, cycle, component):
            return frame

        with TemporaryDirectory() as private:
            reader = load_catalog()
            reader.CACHE = Path(private)
            frame = reader.variable_list(cycle, component)
        if not _valid(frame, cycle, component):
            raise ValueError(f"Invalid variable listing for {cycle} {component}")
        _publish(frame, path)
        return frame
