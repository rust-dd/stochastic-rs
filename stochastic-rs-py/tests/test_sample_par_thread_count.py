"""Seeded `sample_par` is thread-count independent across PyO3; rayon sizes its global pool once, so
each size is a subprocess (Rust guard: `reproducibility_all_processes.rs`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import lru_cache

import numpy as np
import pytest

pytest.importorskip("stochastic_rs")

_SEED = 42
_N = 32
# <= MAX_CHUNKS (`traits/process.rs`, 64): one path per chunk; above it several share a chunk,
# mirroring the Rust guard's `M_ONE_PER_CHUNK` / `M_MULTI_PER_CHUNK` split.
_M_VALUES = (64, 256)
_THREAD_COUNTS = (1, 2, 3, 8)

_WORKER = """
import json
import sys
import stochastic_rs as sr
m = int(sys.argv[1])
p = sr.Gbm(0.05, 0.2, {n}, x0=100.0, t=1.0, seed={seed}).sample_par(m)
print(json.dumps(p.tolist()))
""".format(n=_N, seed=_SEED)


@lru_cache(maxsize=None)
def _sample_par_under(m: int, num_threads: int) -> np.ndarray:
    """Runs `_WORKER` in a fresh subprocess with a rayon pool of `num_threads`; cached, as the
    cases share the `num_threads=1` baseline."""
    env = dict(os.environ, RAYON_NUM_THREADS=str(num_threads))
    result = subprocess.run(
        [sys.executable, "-c", _WORKER, str(m)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"worker(m={m}) under RAYON_NUM_THREADS={num_threads} failed:\n"
        f"{result.stderr}"
    )
    return np.array(json.loads(result.stdout))


@pytest.mark.parametrize("m", _M_VALUES)
@pytest.mark.parametrize("num_threads", _THREAD_COUNTS)
def test_gbm_sample_par_is_thread_count_independent(m, num_threads):
    baseline = _sample_par_under(m, 1)
    other = _sample_par_under(m, num_threads)
    assert baseline.shape == (m, _N)
    assert np.array_equal(baseline, other), (
        f"sample_par(seed={_SEED}, m={m}) differed between "
        f"RAYON_NUM_THREADS=1 and RAYON_NUM_THREADS={num_threads}"
    )


@pytest.mark.parametrize("m", _M_VALUES)
def test_gbm_sample_par_paths_are_distinct(m):
    """Guards against the matrix above passing because every row is the same degenerate value."""
    paths = _sample_par_under(m, 1)
    assert not np.allclose(paths[0], paths[1])


def test_concurrent_batches_preserve_seeded_streams():
    worker = """
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import stochastic_rs as sr

def check(make, shared):
    first = make()
    reference = make()
    start = Barrier(4)

    def sample(_):
        process = first if shared else make()
        start.wait(timeout=10)
        return process.sample_par(13)

    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(sample, range(4)))
    if shared:
        # A seed per row below the chunk limit. Worker scheduling can permute their ownership.
        rows = sorted(row.tobytes() for batch in batches for row in batch)
        assert rows == sorted(row.tobytes() for row in reference.sample_par(52))
        np.testing.assert_array_equal(first.sample_par(1), reference.sample_par(1))
    else:
        expected = reference.sample_par(13)
        for batch in batches:
            np.testing.assert_array_equal(batch, expected)

for dtype in (np.float32, np.float64):
    for shared in (False, True):
        check(lambda: sr.Gbm(0.03, 0.2, 33, 100.0, seed=42, dtype=dtype), shared)
        check(lambda: sr.Fgn(0.7, 33, seed=42, dtype=dtype), shared)
        check(lambda: sr.Heston(1.0, 0.04, 0.4, -0.5, 0.03, 33, 100.0, 0.04, seed=42, dtype=dtype), shared)
"""
    subprocess.run(
        [sys.executable, "-c", worker],
        env=dict(os.environ, RAYON_NUM_THREADS="4"),
        check=True,
        timeout=60,
    )


def test_terminal_streams_are_thread_count_independent():
    worker = """
import sys
import stochastic_rs as sr

for dtype in ("f32", "f64"):
    opts = dict(seed=109, dtype=dtype)
    processes = (
        sr.Gbm(0.05, 0.2, 34, 100.0, **opts),
        sr.Ou(1.5, 0.08, 0.1, 34, 0.2, **opts),
        sr.Cir(1.5, 0.04, 0.55, 34, 0.01, **opts),
        sr.Heston(2.0, 0.04, 0.4, -0.7, 0.03, 34, 100.0, 0.04, **opts),
    )
    for model in processes:
        terminal = model.sample_terminal_spot if isinstance(model, sr.Heston) else model.sample_terminal
        sys.stdout.buffer.write(terminal(513).tobytes())
        sys.stdout.buffer.write(model.sample_par(1).tobytes())
"""

    def sample(threads):
        return subprocess.check_output(
            [sys.executable, "-c", worker],
            env=dict(os.environ, RAYON_NUM_THREADS=str(threads)),
            timeout=60,
        )

    baseline = sample(1)
    assert baseline and sample(8) == baseline
