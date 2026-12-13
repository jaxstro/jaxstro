"""Compile-stage accounting of JAX programs through ``jax.monitoring``.

A leaf module: it imports only JAX, so any package (stellax runs, lab studies, gravax) can record where its
compile time goes without importing another package.

JAX reports three stages per compiled program (``jax/_src/dispatch.py:59-61``, ``log_elapsed_time``, each with the
program's ``fun_name``): tracing the Python function to a jaxpr, lowering the jaxpr to an MLIR module, and the XLA
backend compile. The persistent compilation cache reports hits and misses (``jax/_src/compiler.py:468-490``). A cache
hit skips the backend compile but not tracing or lowering, so the three are kept separate.

Listeners run in the thread that compiles. ``CompileEvents`` attributes each duration to that thread's name, so a
driver that compiles some programs in background threads can separate the main thread's split from the overlapping
background work.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any

from jax import monitoring

TRACE = "/jax/core/compile/jaxpr_trace_duration"
LOWER = "/jax/core/compile/jaxpr_to_mlir_module_duration"
BACKEND = "/jax/core/compile/backend_compile_duration"
CACHE_HIT = "/jax/compilation_cache/cache_hits"
CACHE_MISS = "/jax/compilation_cache/cache_misses"
CACHE_SAVED = "/jax/compilation_cache/compile_time_saved_sec"
CACHE_RETRIEVAL = "/jax/compilation_cache/cache_retrieval_time_sec"

_STAGES = {TRACE: "trace", LOWER: "lower", BACKEND: "backend"}


def _top(table: dict[str, float], n: int) -> list[list[Any]]:
    """The ``n`` largest entries of ``table`` as [name, seconds], largest first."""
    return list(map(list, sorted(table.items(), key=lambda kv: -kv[1])[:n]))


@dataclass
class CompileEvents:
    """Accumulate JAX compile-stage durations and cache events while active.

    Usage::

        with CompileEvents() as ev:
            run()
        ev.summary()   # trace_s, lower_s, backend_compile_s, n_backend_compiles, cache_hits, ...
        ev.record()    # the same split per thread and the slowest programs per stage

    ``phase`` labels the durations recorded while it is set (for example "startup" and "evolution" in one run).
    Host code; the tables are filled by the listeners, so reading them needs no loop over events.
    """

    seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    by_fun: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    by_stage_fun: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "trace": defaultdict(float),
            "lower": defaultdict(float),
            "backend": defaultdict(float),
        }
    )
    by_thread: dict[str, dict[str, float]] = field(
        default_factory=lambda: defaultdict(
            lambda: dict.fromkeys(_STAGES.values(), 0.0)
        )
    )
    phase: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _active: bool = False

    def _on_duration(
        self, event: str, duration_secs: float, **kwargs: str | int
    ) -> None:
        if not self._active:
            return
        with self._lock:
            self.seconds[event] += duration_secs
            self.counts[event] += 1
            stage = _STAGES.get(event)
            if stage is None:
                return
            fun = str(kwargs.get("fun_name", "?"))
            if event == BACKEND:
                self.by_fun[fun] += duration_secs
            self.by_stage_fun[stage][fun] += duration_secs
            thread = threading.current_thread().name
            self.by_thread[f"{self.phase}:{thread}" if self.phase else thread][
                stage
            ] += duration_secs

    def _on_event(self, event: str, **kwargs: Any) -> None:
        if self._active:
            with self._lock:
                self.counts[event] += 1

    def __enter__(self) -> "CompileEvents":
        monitoring.register_event_duration_secs_listener(self._on_duration)
        monitoring.register_event_listener(self._on_event)
        self._active = True
        return self

    def __exit__(self, *exc: object) -> None:
        self._active = False
        monitoring.unregister_event_duration_listener(self._on_duration)
        monitoring.unregister_event_listener(self._on_event)

    def summary(self, prefix: str = "") -> dict[str, float | int | str]:
        """Totals over every thread: stage seconds, counts, cache events and the three slowest backend compiles."""
        out: dict[str, float | int | str] = {
            f"{prefix}trace_s": self.seconds[TRACE],
            f"{prefix}lower_s": self.seconds[LOWER],
            f"{prefix}backend_compile_s": self.seconds[BACKEND],
            f"{prefix}n_traces": self.counts[TRACE],
            f"{prefix}n_backend_compiles": self.counts[BACKEND],
            f"{prefix}cache_hits": self.counts[CACHE_HIT],
            f"{prefix}cache_misses": self.counts[CACHE_MISS],
            f"{prefix}cache_saved_s": self.seconds[CACHE_SAVED],
        }
        top = _top(self.by_fun, 3)
        rank = range(1, len(top) + 1)
        out.update(
            zip(map(f"{prefix}top{{}}_compile_s".format, rank), map(itemgetter(1), top))
        )
        out.update(
            zip(
                map(f"{prefix}top{{}}_compile_fn".format, rank), map(itemgetter(0), top)
            )
        )
        return out

    def record(self, top: int = 5) -> dict[str, Any]:
        """``summary()`` plus the cache retrieval seconds, the stage seconds per (phase, thread) and the ``top``
        slowest programs of each stage, as JSON-ready values."""
        with self._lock:
            out: dict[str, Any] = dict(self.summary())
            out["cache_retrieval_s"] = self.seconds[CACHE_RETRIEVAL]
            # copies: the listeners keep adding to the live tables after the record is taken
            out["by_thread"] = dict(
                zip(self.by_thread, map(dict, self.by_thread.values()))
            )
            stages = list(self.by_stage_fun)
            out["top_programs"] = dict(
                zip(stages, map(_top, self.by_stage_fun.values(), [top] * len(stages)))
            )
        return out


__all__ = [
    "BACKEND",
    "CACHE_HIT",
    "CACHE_MISS",
    "CACHE_SAVED",
    "CompileEvents",
    "LOWER",
    "TRACE",
]
