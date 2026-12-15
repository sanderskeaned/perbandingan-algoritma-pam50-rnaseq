"""Cross-platform, process-held exclusive lock for one scientific run."""
from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO


class RunAlreadyActive(RuntimeError):
    pass


class RunLock:
    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / ".run.lock"
        self._handle: BinaryIO | None = None

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            handle = self.path.open("r+b")
        except FileNotFoundError:
            try:
                handle = self.path.open("x+b")
            except FileExistsError:
                handle = self.path.open("r+b")
        except PermissionError as exc:
            raise RunAlreadyActive(f"run already active: {self.path.parent}") from exc
        try:
            handle.seek(0)
            try:
                first = handle.read(1)
            except PermissionError as exc:
                raise RunAlreadyActive(f"run already active: {self.path.parent}") from exc
            if first == b"":
                handle.write(b" ")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RunAlreadyActive(f"run already active: {self.path.parent}") from exc
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RunAlreadyActive(f"run already active: {self.path.parent}") from exc
            self._handle = handle
            # Keep the locked byte fixed. Windows range locks may reject an
            # unlock if the locked region is resized while held.
            return self
        except BaseException:
            handle.close()
            raise

    def __exit__(self, *_exc: object) -> None:
        if self._handle is None:
            return
        handle = self._handle
        self._handle = None
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def run_is_locked(run_dir: Path) -> bool:
    try:
        with RunLock(run_dir):
            return False
    except RunAlreadyActive:
        return True
