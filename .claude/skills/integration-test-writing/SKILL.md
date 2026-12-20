---
name: integration-test-writing
description: Conventions for writing integration tests in stochastic-rs. Pinned-seed mandate, golden-numerics paper-reference pattern, no-debug-test rule, feature-gating discipline. Invoke when adding tests under tests/ or when a test is flaky.
---

# Integration test writing — stochastic-rs

This SKILL codifies the testing conventions that prevent the common
failure modes the audits caught:

- **§4.6 trap (rc.0):** a test compiled fine with a feature enabled
  but failed on `--no-default-features` because the test imported a
  helper from a feature-gated module without gating itself. (The
  then-culprit BLAS gate no longer exists — linalg is ungated faer
  now — but the lesson holds for every remaining gate: `python`,
  `metal`, `gpu`, `ai`.)
- **Fukasawa flake (rc.1):** a `Fou` built with `Unseeded` inside a test
  produced sporadic CI failures; the fix was to pass
  `Deterministic::new(seed)` instead. (The `Fou::seeded(...)`
  constructor that shipped that fix no longer exists — the seed is now
  `new`'s last parameter. See `add-diffusion-process` §2.)
- **§6.1 drift:** a benchmark dragged a "test helper" into the bench
  binary, kept compiling for 6 months without anyone running it, then
  broke when the underlying API changed.

The rules here keep the suite reproducible, gateable, and pruned.

## 1. The pinned-seed mandate

**Every test that draws random numbers must seed its RNG.** No
`thread_rng()`, no `rand::rng()`, no `OsRng::default()`, no
`random::<f64>()`.

### 1.1 The seed reaches the stream through `.seeded(&seed)`, never through a draw

This is the trap that cost a red CI on main. A `Simd*` law is stateless;
its stream is a `Seeded<D>` built with `.seeded(&seed)`, and the bulk
draws take no rng at all:

```rust
fn fill_slice(&mut self, out: &mut [T])    // on `Seeded<D>`: one argument, no RNG
```

So the seed has exactly one way into a stream, and it is `.seeded`:

```rust
// WRONG — `&Unseeded` reseeds from entropy on every run
let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Unseeded);
dist.fill_slice(&mut x);
```

```rust
// RIGHT — the seed reaches the stream that is actually used
let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(42));
dist.fill_slice(&mut x);
```

`anderson_darling.rs` shipped the wrong form for months with a comment
claiming it defended against flakiness. It did not; it was three
unseeded draws.

The one draw that does take an rng is the stateless law's honest
`Distribution::sample(&mut rng)`: it draws from exactly the rng you pass,
so a test seeds that rng (`SimdRng::from_seed(s)`) instead.

### 1.2 Statistical assertions need more than one seed

A correct hypothesis test still rejects a true null at rate `alpha`, and
the SIMD stream differs between platforms — so a seed verified on
aarch64 is an unverified coin flip on the x86_64 CI runner. For any
assertion of the form "p-value must be large" or "estimate must be close",
run **three pinned seeds and assert on the best**:

```rust
let best_p = [2718u64, 999, 42]
  .into_iter()
  .map(|seed| run_test(normal_sample(seed, 700)).p_value)
  .fold(0.0_f64, f64::max);
assert!(best_p > 0.01, "every seed gave p <= 0.01 (best {best_p}); likely a bug");
```

That puts false failures near 1e-6 on any target while staying bit-exact
per platform.

### 1.3 Prefer a robust estimator over a lenient threshold

When a rate or slope is estimated from noisy level data, fix the
*estimator*, not the tolerance. `mlmc_convergence_rates_and_bs_comparison`
averaged consecutive log-ratios, which amplifies noise wherever the
denominator is small; across six seeds its α spanned 0.60 to 2.02. A
least-squares slope over all levels (Giles 2015 §2.1) held 1.02 to 1.58
on the same data.

For processes that take a seed source as the last constructor argument:

```rust
let fou = Fou::new(0.3, 0.001, -3.2, 1.0, 500, None, None, Deterministic::new(42));
```

A Monte Carlo pricer or estimator in quant takes its seed through
`with_seed` and defaults to `Unseeded`, so a test that leaves it out
draws fresh entropy:

```rust
let est = McBarrierPricer::new(0.2, 4_000, 32)
  .with_seed(Deterministic::new(42))
  .price(&up_and_out, 100.0, 0.03, 0.0, 1.0);
```

Pin the seed at a value where the test passes with margin > 5σ — the
roll-spread test in `microstructure/spread.rs` documents seed = 11
because that's where the empirical mean lands well within tolerance.

## 2. Golden numerics from a paper

When a test asserts agreement with a paper's published table:

```rust
/// Call price 6.8061 at (S=100, K=100, T=0.5, σ²=0.04, κ=2, θ=0.04, σ_v=0.5, ρ=-0.5).
/// Reference: Heston (1993), RFS 6(2), 327-343, Table 1, row 4, DOI 10.1093/rfs/6.2.327
#[test]
fn heston_table1_row4() {
    // Model parameters on the struct.
    let model = HestonPricer::new(HestonParams { v0: 0.04, kappa: 2.0, theta: 0.04, sigma: 0.5, rho: -0.5 });
    // Market query at the call: s, k, r, q, tau.
    let call = model.price_call(100.0, 100.0, 0.0, 0.0, 0.5);
    assert!(
        (call - 6.8061).abs() < 5e-3,
        "call = {call}, expected 6.8061 ± 5e-3"
    );
}
```

The model/query split is what makes a paper's *whole* table one test
rather than one test per row — build the model once and sweep the query,
taking every `want` from the published table and none from your own run:

```rust
// (strike, published call price) — transcribe these from the paper.
for &(k, want) in &TABLE_1_ROWS {
    let call = model.price_call(100.0, k, 0.0, 0.0, 0.5);
    assert!((call - want).abs() < 5e-3, "K={k}: {call} vs {want}");
}
```

Cite the paper + table + row in the doc comment so a future reader can
verify the constant against the published source. Mark the tolerance
explicitly (`5e-3` here corresponds to fewer than 0.1 % relative
error).

## 3. No `#[test] fn debug_*`

Do not commit ad-hoc `fn debug_thing` test functions for one-off
investigations. They:
- Run in CI and slow the suite.
- Drift from current API and break months later.
- Litter the test output.

If you wrote one for debugging, delete it before committing. Real
regression tests stay; debug breadcrumbs go.

## 4. Feature-gating discipline

If a test depends on a Cargo feature (e.g. uses a `metal`-gated
backend), gate the *test* explicitly:

```rust
#[cfg(metal_backend)]
#[test]
fn metal_backend_test() { /* ... */ }
```

`metal_backend`, `accelerate_backend` and `device_backend` are the aliases
`stochastic-rs-stochastic/build.rs` emits for that crate's own targets; a test of
the umbrella spells the gate out, `all(feature = "metal", target_os = "macos",
target_arch = "aarch64")`.

If the entire test module depends on a feature, gate the module:

```rust
#![cfg(metal_backend)]
mod metal_tests {
    // ...
}
```

The §4.6 trap was a test that imported a helper that only existed under
a feature gate — without gating itself. The test compiled fine because
the surrounding suite implicitly had the feature enabled, then broke
when someone ran with `--no-default-features`.

Verification: the release-checklist mandates `cargo test --workspace
--no-default-features` to catch missing gates.

## 5. Tests in `tests/it/` vs in-module `#[cfg(test)]`

| Location | Use for |
|---|---|
| `src/foo.rs` `#[cfg(test)] mod tests { ... }` | Unit tests of the module's own functions |
| `tests/it/foo_integration.rs` | Cross-crate / cross-module integration |

Add new integration tests under `tests/it/` and register each top-level module
in `tests/it/main.rs`. Cargo's test discovery is disabled in these manifests.
Use the public API of the crate under test. Run a module with
`cargo test -p <crate> --test it <module>::`.

Tests that change the process environment (`device_handle_env`), install a
global logger (`feller_warning_log`) or replace the allocator (`mc_memory`)
have separate `[[test]]` entries. Keep their process state isolated.

## 6. Tolerance taxonomy

| Domain | Typical tolerance |
|---|---|
| Closed-form analytic (matches paper) | 1e-12 (float64 noise) |
| Iterative analytic (Brent root, Padé exp) | 1e-9 |
| Monte Carlo with N=10⁵ paths | 1e-2 (1 % of price) |
| Monte Carlo with N=10⁴ paths | 1e-1 (10 %) |
| Calibrator RMSE on synthetic data | 1e-3 |
| Pinned-seed estimator on n=10⁴ samples | depends on σ/√N — compute |

Don't pad the tolerance to make the test pass on a flaky path.
Either:
- Increase N until the test passes within the natural tolerance.
- Fix the test to compare a less-noisy summary statistic.
- Accept the test is fundamentally noisy and document the seed
  selection rationale.

## 6b. Law tests: the model's own closed form

`stochastic-rs-stochastic/tests/it/laws.rs` holds each process to what its
source paper states, as opposed to `device_law`, which holds a device to
this crate's CPU sampler. The distinction earns its keep: the two
literature bugs of September 2026 (the fractional Brownian field's
correction term, the tempered-stable series divisor) were invisible to a
host-device comparison because host and device were wrong together, and the
ziggurat's folded tail was invisible to a KS test because it misplaced
5.8e-4 of the mass.

Four rules the suite runs on:

- **No tolerance is chosen.** Take the statistic per path, and compare its
  mean to the closed form through the standard error *across* paths
  (`common::holds`, five of them). Paths are independent, so that standard
  error is valid whatever the dependence inside a path is — which is what
  lets a persistent GARCH or a mean-reverting rate be tested this way at
  all.
- **A discretisation is part of the statement.** Every diffusion here steps
  Euler-Maruyama, so the sampler's law is the chain's, not the model's: an
  OU chain's stationary variance is `σ²/(2θ − θ²dt)`. `holds_within` takes
  that difference of two closed forms as the band's bias term, computed, not
  chosen. A case needing a large one is a case whose step is too coarse to
  be testing the model.
- **Pick a statistic that converges.** A transform (`E[cos uX]`, `E[e^{−uX}]`)
  is bounded, so it has a standard error even for a law with no mean — an
  α-stable subordinator is only reachable this way. A sample autocorrelation
  is a ratio of two sums whose bias runs to six standard errors at `ρ ≈ 0.99`;
  the autocovariance about a known mean has none. A sample kurtosis needs the
  eighth moment, a sample `m3` the sixth — a Student t at `η = 5` has neither.
- **Correct a known estimator bias rather than widen the band.** An
  autoregressive slope is low by `2φ/n` (Marriott & Pope 1954); the reversion
  rate in `laws/short_rate.rs` applies that correction and keeps the band at
  five standard errors of the estimator itself.

State the sensitivity where it is not obvious: an OU path of length `T`
carries relative information `√(2/(θT))` about `θ`, so 256 paths of `T = 64`
catch a reversion rate wrong by 5 % and nothing finer.

## 7. Things that should always panic (and prove it)

For invariants that must hold:

```rust
#[test]
#[should_panic(expected = "n must satisfy `n >= 2`, got n = 1")]
fn rejects_n_below_two() {
    let _ = Fou::<f64>::new(0.5, 0.0, 1.0, 0.1, 1, None, None);
}
```

The `expected = "..."` string anchor is **mandatory**. Without it,
`#[should_panic]` accepts any panic, including the wrong one (e.g. a
later index-out-of-bounds inside the constructor masking the missing
validation).

## 8. Common patterns

### Comparing to scipy / R

If a test compares to a Python / R reference, embed the exact command
in the doc comment:

```rust
/// `scipy.linalg.expm(np.array([[-0.1, 0.1], [0.05, -0.05]]))` is
/// `[[0.90713, 0.09287], [0.04643, 0.95357]]`.
#[test]
fn expm_matches_scipy() { /* ... */ }
```

Reproducibility from the doc comment alone is the standard.

### Round-trip tests

For serialisation, parameter parsing, type conversions:

```rust
#[test]
fn params_roundtrip_through_dvector() {
    let p1 = SabrParams::new(0.2, 0.5, -0.5, 0.3);
    let v: Array1<f64> = p1.clone().into();
    let p2 = SabrParams::from(v);
    assert_eq!(p1, p2);
}
```

### Property-based shape tests

For variance / covariance / monotonicity properties:

```rust
#[test]
fn fbm_variance_scales_as_t_2h() {
    for h in [0.3, 0.5, 0.7] {
        for t in [0.5, 1.0, 2.0] {
            let var_empirical = mc_variance(h, t, n_paths = 50_000, seed = 42);
            let var_theory = t.powf(2.0 * h);
            assert!(
                ((var_empirical - var_theory) / var_theory).abs() < 0.05,
                "h={h}, t={t}: emp={var_empirical}, theory={var_theory}"
            );
        }
    }
}
```

## 9. Anti-patterns

- **Do not** rely on `thread_rng()` for any test that asserts a
  numeric.
- **Do not** commit `fn debug_*` tests.
- **Do not** use `#[should_panic]` without the `expected = "..."`
  anchor.
- **Do not** loosen tolerances to mask flakes. Fix the seed or fix the
  test.
- **Do not** gate on the *worst* of the pinned seeds. Every "must not
  reject" assertion takes the best: the worst-of-three form fails a correct
  sampler about three times in a hundred runs, which is where this
  workspace's "transient" GoF failures came from (fixed 2026-09-06 across
  `gof_support`, `normal`, `exp`, `gamma`, and the two `stochastic-rs-stats`
  goodness-of-fit modules).
- **Do not** add a test that imports a feature-gated symbol without
  gating the test itself.
- **Do not** put feature-gated `use` statements above the
  `#[cfg(test)]` boundary; the import must be inside the gate.

## 10. Reference suite

- `pricing/heston.rs::tests` — paper-table golden numerics.
- `vol_surface/svi.rs::tests` — closed-form derivatives + roundtrip.
- `microstructure/spread.rs::tests` — explicit seed pinning + tolerance
  rationale comments.
- `credit/migration.rs::tests` — scipy-cross-checked expm reference.

## Related SKILLs

- `bench-writing` — for `[[bench]] required-features` gating.
- `feature-flag-management` — gating discipline.
- `release-checklist` — runs the test matrix as a release gate.
