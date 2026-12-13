# src/jaxstro/cache_budget.py

"""Size budget of the persistent JAX compilation cache. Host file I/O: standard library only, no jax."""

from __future__ import annotations

import os
import time

#: Size budget of the persistent compilation cache [bytes] (Anna, 2026-10-04: 20 GB). Without one the
#: shared cache reached 125 GB in a week, when programs closed over the physics tables (up to 1.07 GB
#: per entry). ``prune_cache`` enforces it at process start, not JAX's own limit: with
#: ``jax_compilation_cache_max_size`` set, every write stats each entry and reads its atime file under
#: one file lock that every read also takes (jax/_src/lru_cache.py). Measured 2026-10-30 at 27,379
#: programs: 1.82 s per write of any size, and 5.1 to 42 s for a test of 18 cached programs that takes
#: under 0.05 s without the limit. ``JAXSTRO_JAX_CACHE_MAX_BYTES`` overrides the budget; 0 or less
#: turns pruning off.
CACHE_MAX_BYTES = 20 * 1024**3

#: A prune goes down to this fraction of the budget, so that prunes stay rare.
PRUNE_TO_FRACTION = 0.75
#: Seconds between prunes of one cache directory.
PRUNE_INTERVAL = 6 * 3600.0
PRUNE_STAMP = ".last_prune"


def prune_cache(cache_dir: str, max_bytes: int | None = None) -> int:
    """Take a cache above its budget down to 3/4 of it, least recently read first.

    The order is the file's own ``st_atime``. The filesystem does not keep it current: APFS and relatime
    ext4 update it on a read only while it is older than the file's change time, so an entry's time stops
    at its first read after its write (measured 2026-11-24 on APFS: a read at 07:14 left 02:44; the prune
    then kept 38 entries over 100 MB, 15.8 GB, and removed the thousands of small programs every test
    run needs, 13,959 misses in one run). ``record_read`` sets it at every hit (``jaxconfig`` installs it
    on JAX's cache), one ``utime`` call and no lock. Removes the ``-atime`` files that JAX's own limit
    left. A process reading an entry as it goes loses one hit: JAX treats a failed
    read as a miss. Several processes may prune one directory at once (three legs of a merge gate started
    together on 2026-11-24: one died on an entry another had just removed), so a file that is gone when it is
    read or removed is skipped, and it counts as removed by the process that removed it. Returns the number of
    entries this call removed.
    """
    if max_bytes is None:
        max_bytes = int(os.environ.get("JAXSTRO_JAX_CACHE_MAX_BYTES", CACHE_MAX_BYTES))
    entries = []
    with os.scandir(cache_dir) as listing:
        for entry in listing:
            try:
                if entry.name.endswith("-cache"):
                    stat = entry.stat()
                    entries.append((stat.st_atime, stat.st_size, entry.path))
                elif entry.name.endswith("-atime"):
                    os.unlink(entry.path)
            except (
                FileNotFoundError
            ):  # removed by another process's prune since the listing
                continue
    total = sum(size for _, size, _ in entries)
    if max_bytes <= 0 or total <= max_bytes:
        return 0
    removed = 0
    for _, size, path in sorted(entries):
        if total <= PRUNE_TO_FRACTION * max_bytes:
            break
        try:
            os.unlink(path)
            removed += 1
        except (
            FileNotFoundError
        ):  # another process's prune removed it: its bytes are gone all the same
            pass
        total -= size
    return removed


def record_read(path: str | os.PathLike) -> None:
    """Set a cache entry's access time to now, after a hit: the order ``prune_cache`` reads. A missing
    entry (pruned by another process between the read and this call) is not an error."""
    try:
        os.utime(path)
    except OSError:
        pass


def prune_if_due(cache_dir: str) -> None:
    """Prune once per ``PRUNE_INTERVAL``; the stamp is written first, so concurrent starts do not all prune."""
    stamp = os.path.join(cache_dir, PRUNE_STAMP)
    if os.path.exists(stamp) and time.time() - os.stat(stamp).st_mtime < PRUNE_INTERVAL:
        return
    with open(stamp, "w"):
        pass
    prune_cache(cache_dir)


__all__ = ["CACHE_MAX_BYTES", "prune_cache", "prune_if_due", "record_read"]
