---
name: python-bindings
description: Maintain, extend and verify the PyO3 classes and functions exposed by stochastic_rs.
---

# Python bindings

The producer crates own their wrappers. `stochastic-rs-py/src/lib.rs` assembles an internal extension called `stochastic_rs._native`. The distributable Python package lives under `stochastic-rs-py/python/stochastic_rs`. Public imports always use `import stochastic_rs as sr`.

## Choose a binding

| API | Start with | Registration |
| --- | --- | --- |
| Distribution | `stochastic-rs-distributions/src/macros.rs`, `normal.rs` and `poisson.rs` | `src/distributions.rs` |
| Process | `stochastic-rs-stochastic/src/macros/process.rs`, `python_paths.rs` and `diffusion/gbm.rs` | `src/stochastic.rs` |
| Pricer or calibration | `stochastic-rs-quant/src/python`, especially `query.rs` | `src/quant.rs` |
| Copula | `stochastic-rs-copulas/src/python.rs` and its modules | `src/copulas.rs` |
| Estimator | `stochastic-rs-stats/src/python` | `src/stats.rs` |
| Optional neural surrogate | `stochastic-rs-ai/src/python.rs` | `src/ai.rs` |

The registration column is relative to `stochastic-rs-py`. Add the class to exactly one `register` function. Use `m.add_class::<PyFoo>()?` or `m.add_function(pyo3::wrap_pyfunction!(foo, m)?)?`. Keep the Rust wrapper identifier private to the implementation. Give every new class a public name, a concise class docstring, `module = "stochastic_rs"` and `dict` for the common Python protocols. Hide the Rust wrapper from public Rust docs when it is outside a Python-only module. Use a single public name without a `Py` prefix or compatibility alias. Check for collisions across producer crates.

## Laws and paths

The law macros take the public name explicitly. A floating law looks like this.

```rust
py_distribution!(PyNormal, "Normal", SimdNormal,
  sig: (mu, sigma, seed=None, dtype=None),
  params: (mu: f64, sigma: f64)
);
```

Use `py_distribution_int!` for integer samples. The shared implementation calls the Rust law for density, CDF, quantile and moments. Test unavailable methods separately from undefined moments. Querying the law must leave the random stream unchanged.

For a fixed grid, choose the shape-specific macro. The final `device` argument is for types with an implemented backend.

```rust
py_process_1d!(PyGbm, Gbm, "Gbm",
  sig: (mu, sigma, n, x0, t=None, seed=None, dtype=None),
  params: (mu: f64, sigma: f64, n: usize, x0: f64, t: Option<f64>),
  device
);
```

Use the shared precision extractor and path conversion. Check both dtypes, an invalid dtype, two sequential calls and a fresh seeded replay. One-component batches have shape `(m, n)`. Multiple components use `(m, d, n)`. Preserve axes and the next random draw when `m=0`. Time-capped arrivals may have different lengths and return ragged lists. Test the actual host fallback for dimensions beyond a device limit. Transfer owned arrays to NumPy without a second copy.

## Constructors, callbacks and threading

- Check parameters during construction and preserve the original Rust error text. Validate that a callback is callable before storing it.
- Reuse the producer's error boundary. Map invalid arguments to `ValueError` and runtime failures to `RuntimeError`. Re-raise callback exceptions with the original Python type and traceback. Test that rejected calls leave the sampler usable and produce no panic output.
- The module supports free threading. Keep Python objects in owned PyO3 handles. Make closures passed to workers thread-safe. Extract array inputs through the crate's array-like aliases, then own buffers before detaching.
- Run heavy computations inside `py.detach`. Acquire a stream mutex after detaching. Drop its guard before creating NumPy or Python output. Retain the callback re-entry behavior of the existing wrappers. Check concurrent use in a subprocess with a timeout.
- Keep model parameters on the pricer. Broadcast contract inputs through `price`. The scalar helpers `price_call`, `price_put` and `call_put` take one contract. Calibration returns a typed result with diagnostics. Use named fields in examples.
- Public objects implement configuration equality, readable representation and pickling. Check the constructor and any alternate factory in `_protocols.py`. A changed fit or mutable model must restore its current values. A seeded sampler restarts its configured stream. A callback must itself be pickleable to round-trip.

## Verification

Add an actual construction or factory call to `stochastic-rs-py/tests/test_exports.py` or its case tables, plus behavior and rejection tests in the relevant module. Run from the workspace root with a Python virtual environment active.

```sh
python -m pip install 'maturin>=1.9.4,<2' numpy scipy pytest
maturin develop --release --locked --features ai
python stochastic-rs-py/scripts/generate_stubs.py
python stochastic-rs-py/scripts/generate_stubs.py --check
python stochastic-rs-py/python_smoke.py
python -m pytest stochastic-rs-py/tests
```

Review annotations for methods that return a scalar, a broadcast array or a result class. Commit `__init__.pyi` and keep `py.typed`. The site inventory reads the generated binding groups. Add a running Python example alongside its Rust example. CI checks the installed wheels, including the NumPy floor and free-threaded import. For wheel and source distribution checks see `.github/workflows/pypi.yml`.
