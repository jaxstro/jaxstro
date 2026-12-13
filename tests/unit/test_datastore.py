"""``store_path`` sends a path in a linked worktree to the main checkout's copy (the failure it catches: a worktree
reading an empty data tree, or a store path that drops part of the relative layout)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from jaxstro import datastore


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture(scope="module")
def repo(tmp_path_factory) -> tuple[Path, Path]:
    """A repository with one commit and a linked worktree nested inside it, as the Claude worktrees are."""
    main = tmp_path_factory.mktemp("store") / "pkg"
    main.mkdir()
    _git("init", "-q", cwd=main)
    (main / "tracked.txt").write_text("x")
    (main / ".gitignore").write_text("big/\n")
    _git("add", "tracked.txt", ".gitignore", cwd=main)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init", cwd=main)
    worktree = main / ".claude" / "worktrees" / "w1"
    _git("worktree", "add", "-q", "--detach", str(worktree), cwd=main)
    return main.resolve(), worktree.resolve()


def test_a_worktree_path_maps_to_the_main_checkout_with_its_layout(repo, monkeypatch):
    main, worktree = repo
    monkeypatch.delenv(datastore.STORE_ENV, raising=False)
    target = worktree / "data" / "eos" / "table.npz"
    assert datastore.store_path(target) == main / "data" / "eos" / "table.npz"
    assert datastore.main_checkout(worktree) == main


def test_a_main_checkout_path_is_unchanged(repo, monkeypatch):
    main, _ = repo
    monkeypatch.delenv(datastore.STORE_ENV, raising=False)
    assert datastore.store_path(main / "data" / "a" / "b") == main / "data" / "a" / "b"


def test_the_store_variable_stands_in_for_the_main_checkout(
    repo, monkeypatch, tmp_path
):
    _, worktree = repo
    monkeypatch.setenv(datastore.STORE_ENV, str(tmp_path))
    assert (
        datastore.store_path(worktree / "data" / "x.npz")
        == tmp_path.resolve() / "pkg" / "data" / "x.npz"
    )


def test_git_decides_where_a_file_lives(repo, monkeypatch):
    """A tracked file stays in its checkout; an ignored one (existing or still to be written) is in the store."""
    main, worktree = repo
    monkeypatch.delenv(datastore.STORE_ENV, raising=False)
    assert datastore.locate(worktree / "tracked.txt") == worktree / "tracked.txt"
    assert (
        datastore.locate(worktree / "big" / "table.npz") == main / "big" / "table.npz"
    )
    assert datastore.locate(worktree / "notes.md") == worktree / "notes.md"


def test_a_path_outside_any_checkout_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv(datastore.STORE_ENV, raising=False)
    assert datastore.store_path(tmp_path / "x") == (tmp_path / "x").resolve()
