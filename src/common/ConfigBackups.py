"""The copies of config.yaml taken before something rewrites it, and how long they are kept.

Each copy holds every key and credential the config held, so it is written owner-only and the
folder is thinned at every copy: the `KEPT` newest of the copies taken before a `config_set`,
and a copy taken before a migration for `MIGRATION_DAYS` — the newest of those for good.
A file of any other name in the folder is somebody's own and is left alone.

`KEEP_CONFIG_BACKUP_DIR` moves the folder, for the tests alone: the unit conftest sets it, so a
test that migrates a config in an interpreter of its own (where no monkeypatch reaches) does not
write into the install's cache — the 78 fixture copies of 2026-11-30 … 12-03, a few per run of
the suite. It imports nothing above `common.Paths`, since a migration runs while ConfigManager
is still loading."""
import os
import time
from calendar import timegm
from pathlib import Path
from typing import Optional

from common import PrivateFile
from common.Paths import CACHE_DIR
from common.logging import info, trace

FOLDER_ENV = "KEEP_CONFIG_BACKUP_DIR"
KEPT = 10
MIGRATION_LABEL = "before-migration"
MIGRATION_DAYS = 90
_STAMP_FORMAT = "%Y%m%d-%H%M%S"
_STAMP_LENGTH = len("20261203-073500")


def folder() -> Path:
    return Path(os.environ.get(FOLDER_ENV) or CACHE_DIR / "config-backups")


def _stamp() -> str:
    # Microseconds: a config lane batch writes several keys within one second, and the
    # backup taken before the first write must survive the ones after it.
    now_ns = time.time_ns()
    return time.strftime(_STAMP_FORMAT, time.gmtime(now_ns // 1_000_000_000)) + f"-{now_ns // 1000 % 1_000_000:06d}"


def take(path: Path, label: str = "") -> Path:
    """An owner-only copy of the config at *path*; then the folder is thinned."""
    target_dir = folder()
    target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = target_dir / f"config-{_stamp()}{'-' + label if label else ''}.yaml"
    PrivateFile.copy(path, target)
    dropped = prune()
    info(f"Config: backed up to {target}" + (f", dropped {dropped} old backup(s)" if dropped else ""))
    return target


def _taken_at(backup: Path) -> Optional[float]:
    try:
        return timegm(time.strptime(backup.name[len("config-"):][:_STAMP_LENGTH], _STAMP_FORMAT))
    except ValueError:
        return None


def prune() -> int:
    """Drop the copies past their keep; returns how many went."""
    # A name without a date is no copy taken here, whatever else it says: it has no place in either keep.
    copies = sorted(c for c in folder().glob("config-*.yaml") if _taken_at(c) is not None)
    migrations = [c for c in copies if c.name.endswith(f"-{MIGRATION_LABEL}.yaml")]
    plain = [c for c in copies if c not in migrations]
    horizon = time.time() - MIGRATION_DAYS * 86400
    stale = plain[:-KEPT] + [c for c in migrations[:-1] if _taken_at(c) < horizon]
    for copy in stale:
        copy.unlink()
    if not stale:
        trace(f"Config backups: nothing to drop ({len(plain)} plain, {len(migrations)} from migrations)")
    return len(stale)
