"""``jaxstro.compile_events.CompileEvents``: stage split, thread attribution and listener removal."""

import threading

import jax
import jax.numpy as jnp

from jaxstro.compile_events import CompileEvents


def test_programs_compiled_in_two_threads_are_split_by_thread_and_phase():
    """Catches durations attributed to the wrong thread or phase, a missing stage, or listeners left registered
    after the context exits (a second instance would then double-count). Reference: one new program compiled in the
    main thread under phase "a" and one in a named thread under phase "b", so each (phase:thread) row holds exactly
    one trace and one backend compile, and the totals equal the sum of the rows."""
    x = jnp.arange(7.0)
    main = jax.jit(lambda v: jnp.sin(v) * 3.25 + 0.125)
    side = jax.jit(lambda v: jnp.cos(v) * 1.75 - 0.5)
    with CompileEvents(phase="a") as ev:
        main(x).block_until_ready()
        ev.phase = "b"
        t = threading.Thread(
            target=lambda: side(x).block_until_ready(), name="side-thread"
        )
        t.start()
        t.join()
    rec = ev.record()
    assert set(rec["by_thread"]) == {"a:MainThread", "b:side-thread"}
    assert rec["n_traces"] == 2
    assert rec["n_backend_compiles"] == 2 - rec["cache_hits"]
    for row in rec["by_thread"].values():
        assert row["trace"] > 0.0 and row["lower"] > 0.0
    total = sum(row["trace"] for row in rec["by_thread"].values())
    assert abs(total - rec["trace_s"]) <= 1e-12 * max(rec["trace_s"], 1.0)
    assert {name for name, _ in rec["top_programs"]["trace"]} == {"<lambda>"}

    with CompileEvents() as ev2:
        jax.jit(lambda v: v * 2.5 + 1.0)(x).block_until_ready()
    assert ev2.counts[next(iter(ev2.counts))] >= 1
    assert ev.record()["n_traces"] == 2, "the exited instance kept recording"
