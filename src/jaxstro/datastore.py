"""Where a repository's untracked data lives, for every checkout of it. Host file I/O: standard library only, no jax.

A package reads its bulk data (published tables as shipped, tables built from them, parse caches) from paths under
its repository, and git ignores those files. A linked worktree (``git worktree add``) checks out only the tracked
files, so before this module every worktree started without the data and had to copy or link it in. ``store_path``
maps a path inside any checkout to the same relative path in the one data store, which is the repository's main
checkout: every worktree then reads the files built there, once.

``JAXSTRO_DATA_STORE``, when set, names a directory that stands in for the main checkout of every repository (the
relative layout is kept), for a data store kept outside the repositories or on another machine.

Git decides which files live in the store: ``locate`` sends a path git ignores to the store and keeps a tracked one
in its own checkout, so a branch that changes a tracked file reads its own version, and a build run in a worktree
writes its untracked products to the store. Anna 2026-11-04: data live only in the main checkout; worktrees import
them through this module, never by copies or links.
"""

from __future__ import annotations

import functools
import os
import subprocess
from pathlib import Path

STORE_ENV = "JAXSTRO_DATA_STORE"


@functools.lru_cache(maxsize=None)
def _checkout_root(start: Path) -> Path | None:
    """The working tree holding ``start``: the nearest ancestor with a ``.git`` entry."""
    for directory in (start, *start.parents):
        if (directory / ".git").exists():
            return directory
    return None


@functools.lru_cache(maxsize=None)
def main_checkout(checkout: Path) -> Path:
    """The main working tree of the repository whose working tree is ``checkout``.

    A main checkout holds a ``.git`` directory and is its own answer. A linked worktree holds a ``.git`` file,
    ``gitdir: <common>/worktrees/<name>``, whose directory names the common git directory in its ``commondir``
    file (git's own layout, gitrepository-layout(5)); the main checkout is that directory's parent.
    """
    dot_git = checkout / ".git"
    if dot_git.is_dir():
        return checkout
    line = dot_git.read_text().strip()
    if not line.startswith("gitdir:"):
        raise ValueError(
            f"{dot_git} is neither a git directory nor a gitdir file: {line[:80]!r}"
        )
    gitdir = Path(line.removeprefix("gitdir:").strip())
    if not gitdir.is_absolute():
        gitdir = checkout / gitdir
    common = (gitdir / (gitdir / "commondir").read_text().strip()).resolve()
    return common.parent


def store_path(path: str | Path) -> Path:
    """The data store's copy of ``path``, a path inside a checkout (the file need not exist yet).

    In the main checkout, without ``JAXSTRO_DATA_STORE``, the result is ``path`` itself. A path outside any git
    checkout (an installed package) is returned unchanged.
    """
    path = Path(path).resolve()
    checkout = _checkout_root(path)
    if checkout is None:
        return path
    relative = path.relative_to(checkout)
    configured = os.environ.get(STORE_ENV)
    if configured:
        return (
            Path(configured).expanduser().resolve()
            / main_checkout(checkout).name
            / relative
        )
    return main_checkout(checkout) / relative


@functools.lru_cache(maxsize=4096)
def _ignored(checkout: Path, relative: str) -> bool:
    """Whether git's ignore rules exclude ``relative`` in ``checkout`` (a tracked file never is)."""
    done = subprocess.run(
        ["git", "-C", str(checkout), "check-ignore", "-q", "--", relative],
        capture_output=True,
    )
    if done.returncode not in (0, 1):
        raise RuntimeError(
            f"git check-ignore failed in {checkout}: {done.stderr.decode().strip()}"
        )
    return done.returncode == 0


def locate(path: str | Path) -> Path:
    """Where a data file lives, decided by git: the data store when git ignores ``path``, its own checkout when git
    tracks it (or would). For reads and for writes alike, so a build run in a worktree writes its untracked product
    to the store and its tracked product to the branch.

    A directory whose data git ignores (a table set, a saved run whose notes alone are tracked) is named with
    ``store_path``; ``locate`` is for one file whose status the directory does not settle.
    """
    path = Path(path).resolve()
    checkout = _checkout_root(path)
    if checkout is None:
        return path
    return (
        store_path(path)
        if _ignored(checkout, str(path.relative_to(checkout)))
        else path
    )


__all__ = ["STORE_ENV", "locate", "main_checkout", "store_path"]
