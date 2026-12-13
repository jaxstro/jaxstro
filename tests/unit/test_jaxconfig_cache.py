"""ensure_jax_compilation_cache configures JAX, not only the environment."""

import os
import subprocess
import sys


def _run(program: str) -> str:
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"}
    completed = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return completed.stdout.strip()


def test_existing_directory_set_after_jax_import_is_applied(tmp_path) -> None:
    # JAX reads JAX_COMPILATION_CACHE_DIR only at import; an early return that
    # only echoed the variable left the cache off (config value None).
    program = (
        "import os, jax\n"
        f"os.environ['JAX_COMPILATION_CACHE_DIR'] = {str(tmp_path)!r}\n"
        "from jaxstro.jaxconfig import ensure_jax_compilation_cache\n"
        "ensure_jax_compilation_cache()\n"
        "print(jax.config.jax_compilation_cache_dir)"
    )
    assert _run(program) == str(tmp_path)


def test_default_path_creates_and_applies_the_directory(tmp_path) -> None:
    program = (
        "import jax\n"
        "from jaxstro.jaxconfig import ensure_jax_compilation_cache\n"
        f"path = ensure_jax_compilation_cache(base_dir={str(tmp_path)!r})\n"
        "print(path == jax.config.jax_compilation_cache_dir)"
    )
    assert _run(program) == "True"
    assert (tmp_path / "xla_compilation_cache").is_dir()


def test_no_jax_size_limit_is_set(tmp_path) -> None:
    """Catches JAX's own limit coming back: with it every write scans the whole cache under a lock that
    every read takes (2026-10-30: 1.82 s per write at 27,379 programs, 5.1 to 42 s against under 0.05 s
    for a test of 18 cached programs). -1 is the value at which JAX's cache takes no lock."""
    program = (
        "import jax\n"
        "from jaxstro.jaxconfig import ensure_jax_compilation_cache\n"
        f"ensure_jax_compilation_cache(base_dir={str(tmp_path)!r})\n"
        "print(jax.config.jax_compilation_cache_max_size)"
    )
    assert _run(program) == "-1"


def _entry(directory, name: str, size: int, read_at: float):
    path = directory / f"{name}-cache"
    path.write_bytes(b"x" * size)
    os.utime(path, (read_at, read_at))
    return path


def test_prune_removes_the_least_recently_read_entries_down_to_three_quarters(
    tmp_path,
) -> None:
    """Catches the budget of 2026-10-04 lapsing, or a prune that removes the wrong entries. Five entries of
    400 bytes against a budget of 1000: the target is 750, so 2000 -> 1600 -> 1200 -> 800 -> 400, four
    removed oldest-read first and only the newest kept. Write order is the reverse of read order, so an
    order by mtime removes the newest instead. The ``-atime`` files of JAX's own limit go in any case."""
    from jaxstro.cache_budget import prune_cache

    paths = [_entry(tmp_path, f"p{i}", 400, 1000.0 + i) for i in reversed(range(5))]
    (tmp_path / "p0-atime").write_bytes(b"12345678")
    assert prune_cache(str(tmp_path), max_bytes=1000) == 4
    assert [p.exists() for p in paths] == [True, False, False, False, False]
    assert not (tmp_path / "p0-atime").exists()


def test_prune_under_budget_or_with_the_budget_off_removes_no_entry(tmp_path) -> None:
    """Catches a prune that fires under its budget, or a budget of 0 or -1 read as a limit of zero."""
    from jaxstro.cache_budget import prune_cache

    paths = [_entry(tmp_path, f"p{i}", 400, 1000.0 + i) for i in range(5)]
    for budget in (2000, 0, -1):
        assert prune_cache(str(tmp_path), max_bytes=budget) == 0
    assert all(p.exists() for p in paths)


def test_a_prune_runs_once_per_interval(tmp_path, monkeypatch) -> None:
    """Catches a scan of the whole cache at every process start. Over budget from the first call: the first
    prune runs, a new entry before the interval is left alone, and one after the interval is pruned."""
    import time

    from jaxstro import cache_budget

    monkeypatch.setenv("JAXSTRO_JAX_CACHE_MAX_BYTES", "1000")
    now = time.time()
    first = [_entry(tmp_path, f"a{i}", 400, now - 100 + i) for i in range(5)]
    cache_budget.prune_if_due(str(tmp_path))
    assert sum(p.exists() for p in first) == 1
    second = [_entry(tmp_path, f"b{i}", 400, now - 50 + i) for i in range(5)]
    cache_budget.prune_if_due(str(tmp_path))
    assert all(p.exists() for p in second)
    stamp = tmp_path / cache_budget.PRUNE_STAMP
    os.utime(
        stamp,
        (now - cache_budget.PRUNE_INTERVAL - 1, now - cache_budget.PRUNE_INTERVAL - 1),
    )
    cache_budget.prune_if_due(str(tmp_path))
    assert sum(p.exists() for p in first + second) == 1


def test_a_cache_hit_sets_the_entrys_access_time_and_the_prune_then_keeps_it(
    tmp_path,
) -> None:
    """Catches a prune ordered by times the filesystem does not keep. On APFS a read leaves an entry's
    access time where its first read put it (measured 2026-11-24: a read at 07:14 left 02:44), and the
    prune removed the small programs every run uses while keeping 15.8 GB of large ones. Two entries with
    access times set an hour and two hours back; a hit through JAX's own file cache on the older one must
    set its time to now (the reference is the clock, within a minute), and a prune with a budget of 600
    bytes (two entries of 400; the target is 450) must then remove the other. Without the recording the older entry keeps its time and is the one removed."""
    program = (
        "import os, time\n"
        "from jaxstro.jaxconfig import ensure_jax_compilation_cache\n"
        "from jaxstro.cache_budget import prune_cache\n"
        f"d = ensure_jax_compilation_cache(base_dir={str(tmp_path)!r})\n"
        "from jax._src.lru_cache import LRUCache\n"
        "now = time.time()\n"
        "for name, age in (('older', 7200.0), ('newer', 3600.0)):\n"
        "    path = os.path.join(d, name + '-cache')\n"
        "    open(path, 'wb').write(b'x' * 400)\n"
        "    os.utime(path, (now - age, now - age))\n"
        "cache = LRUCache(d, max_size=-1)\n"
        "assert cache.get('older') == b'x' * 400 and cache.get('absent') is None\n"
        "read = os.stat(os.path.join(d, 'older-cache')).st_atime\n"
        "removed = prune_cache(d, max_bytes=600)\n"
        "print(abs(read - now) < 60.0, removed, sorted(n for n in os.listdir(d) if n.endswith('-cache')))"
    )
    assert _run(program) == "True 1 ['older-cache']"


def test_prune_survives_an_entry_another_process_removed(tmp_path, monkeypatch):
    """Catches: two processes pruning one cache at once, the second dying on an entry the first removed
    (FileNotFoundError in a merge gate's leg, 2026-11-24). Independent value: the budget arithmetic, four entries
    of 100 bytes against a budget of 200, pruned to 150: three are removed, one by the other process."""
    import os

    from jaxstro import cache_budget

    for k in range(4):
        path = tmp_path / f"jit_f{k}-cache"
        path.write_bytes(b"x" * 100)
        os.utime(path, (1000.0 + k, 1000.0 + k))
    real_unlink = os.unlink
    stolen = []

    def unlink(
        path,
    ):  # the other process removes the oldest entry between this one's listing and its unlink
        if not stolen:
            stolen.append(path)
            real_unlink(path)
        real_unlink(path)

    monkeypatch.setattr(cache_budget.os, "unlink", unlink)
    removed = cache_budget.prune_cache(str(tmp_path), max_bytes=200)
    assert removed == 2  # this call's own
    assert sorted(p.name for p in tmp_path.iterdir()) == ["jit_f3-cache"]
