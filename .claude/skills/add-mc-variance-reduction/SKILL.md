---
name: add-mc-variance-reduction
description: How to add a Monte Carlo variance-reduction technique to stochastic-rs-stochastic. Covers antithetic, control-variate, stratified, importance, quasi-MC (Halton/Sobol), and MLMC. Returns McEstimate<T> with 95% CI.
---

# MC variance reduction — stochastic-rs-stochastic

Variance-reduction techniques in `stochastic-rs-stochastic` follow a uniform
contract: an MC estimator returns an `McEstimate<T>` struct carrying
`mean`, `std_err` and `n_samples`, from which the caller can
compute a 95 % confidence interval. New estimators ship with a
**reference test** asserting the variance is genuinely reduced versus
plain MC on a synthetic problem.

This SKILL covers the six classical techniques:

| Technique           | Complexity | Use case |
|---------------------|------------|----------|
| Antithetic          | trivial    | symmetric payoffs (calls / puts under GBM) |
| Control variate     | low        | known-mean control with high correlation |
| Stratified          | medium     | low-dim integrand; deterministic strata |
| Importance sampling | medium     | rare events (deep OTM, default probability) |
| Quasi-MC (Halton/Sobol) | medium  | low-discrepancy sequences; smooth integrands |
| MLMC (Multi-Level)  | high       | path-dependent + grid-discretisation error |

References: Glasserman 2003 (chapters 4 & 5 for AT/CV; 6 for IS; 7 for
QMC); Giles 2015 for MLMC.

## 1. The `McEstimate<T>` contract

```rust
// stochastic-rs-stochastic/src/mc/mod.rs

#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct McEstimate<T: FloatExt> {
    /// Estimated mean.
    pub mean: T,
    /// Sample standard deviation (`n − 1` denominator) over `√n`, or `NaN` for fewer than two
    /// samples. An exact payoff without simulation has zero standard error.
    pub std_err: T,
    /// Number of samples used.
    pub n_samples: usize,
}

impl<T: FloatExt> McEstimate<T> {
    /// Stores precomputed statistics verbatim, including zero sample counts and NaN estimates.
    pub const fn new(mean: T, std_err: T, n_samples: usize) -> Self;

    /// Symmetric confidence interval `[mean ± z · std_err]`.
    pub fn confidence_interval(&self, z: T) -> (T, T);
    /// 95% confidence interval (z = 1.96).
    pub fn ci_95(&self) -> (T, T);
}
```

Field names are `std_err` and `n_samples` — not `stderr` / `n_paths`.
There is **no `vr_factor` method**; compute the ratio yourself in the
§7 test.

Estimators always return `McEstimate<T>`, never raw `f64`. This keeps
the variance information attached to the point estimate; callers
asking for a CI never have to chase down the standard error separately.

### One accumulator for every estimator

Every estimator hands its per-path values to the crate-private
`mc::estimate_from_samples(samples)` and returns what it gives back. The
helper accumulates in `f64` with Welford's update (Welford 1962,
DOI 10.1080/00401706.1962.10490022) whatever `T` is, uses the `n − 1` sample
variance, and reports `std_err = sqrt(s² / n)`. Fewer than two samples have
no variance estimate: no samples give a `NaN` mean and `std_err`, one sample
a `NaN` `std_err`. A `NaN` or infinite payoff keeps the `std_err` `NaN`.

The helper is a thin wrapper over the public `mc::Welford` accumulator.
State that receives its samples in batches (MLMC's per-level statistics)
holds a `Welford` per stream and `extend`s it with each batch; `count()`,
`mean()`, `sample_variance()` and `std_err()` read it back, and
`McEstimate::from(&acc)` turns it into the result type. `Welford::merge`
combines two accumulators (Chan, Golub and LeVeque 1983, eq. 1.5). There is
one recurrence in the crate.

Never write a `sum` / `sum_sq` loop of your own. `sum_sq / n − mean²`
cancels on a near-constant payoff (a negative variance, a `NaN` `std_err`)
and a running `f32` sum stops growing past 2^24. Serial and parallel twins
share the accumulator, so they cannot drift onto different formulas.

A parallel estimator goes through `mc::welford::par_welford_seeded(n, seed,
sample)`, never through a `Vec` of all the samples and never through rayon's
`reduce`. A `Vec` leaves a serial pass over every sample after the parallel
region (Amdahl: about 3 ns a path, +60% on a cheap payoff); `reduce` shapes its
merge tree by the pool, so the last bits change with the thread count.
`par_welford_seeded` cuts the indices into the data-derived chunks of
`ProcessExt::sample_par`, forks one standard normal stream per chunk from
`seed` on the calling thread in chunk order, folds each chunk into its own
`Welford` in parallel and merges the chunks sequentially in chunk order; the
`sample(i, &mut stream)` closure draws from its chunk's stream. Never fork
inside the parallel map: `Seeded::fork` advances its basis on every call, so
the order the workers reach it would decide which chunk gets which stream.

### The estimator signature

The shipped estimators take a **payoff closure over a normal draw** and,
last, the seed source `&S: SeedExt` the draws come from (`&Unseeded` for
fresh entropy, `&Deterministic::new(s)` to reproduce):

```rust
// mc/antithetic.rs
pub fn estimate<T, F, S>(n_paths: usize, dim: usize, payoff: F, seed: &S) -> McEstimate<T>
where T: FloatExt, F: Fn(&Array1<T>) -> T, S: SeedExt;
pub fn estimate_par<T, F, S>(…, seed: &S) -> McEstimate<T> where F: … + Sync;

// mc/control_variates.rs
pub fn estimate<T, F, G, S>(
    n_paths: usize, dim: usize, payoff: F, control: G, control_mean: T, seed: &S,
) -> McEstimate<T>;

// mc/importance_sampling.rs
pub fn estimate<T, F, S>(
    n_paths: usize, dim: usize, payoff: F, shift: &Array1<T>, seed: &S,
) -> McEstimate<T>;

// mc/stratified.rs
pub fn estimate<T, F, S>(n_paths: usize, dim: usize, payoff: F, seed: &S) -> McEstimate<T>;
pub fn stratified_normals_1d<T, S>(n: usize, seed: &S) -> Array1<T>;
pub fn stratified_normals<T, S>(n_samples: usize, dim: usize, seed: &S) -> Array2<T>;
```

Match that shape for a new technique: `(n_paths, dim, payoff, …, seed)`,
returning `McEstimate<T>`, with an `estimate_par` twin where the payoff
can be `Sync`. A seeded estimator's test pins its seed: equal seeds give
equal bits, and `estimate_par` gives the same bits under any pool size.

## 2. Antithetic — the cheapest win

For an SDE driven by `Z ~ N(0, 1)`:

```rust
// mc/antithetic.rs — the shipped body
pub fn estimate<T, F, S>(n_paths: usize, dim: usize, payoff: F, seed: &S) -> McEstimate<T>
where T: FloatExt, F: Fn(&Array1<T>) -> T, S: SeedExt
{
    let two = T::from_f64_fast(2.0);
    // The workspace's own Gaussian stream: `rand_distr` and `StdRng` are for benches only.
    let mut normal = SimdNormal::<T>::new(T::zero(), T::one()).seeded(seed);
    let mut z = Array1::<T>::zeros(dim);
    estimate_from_samples((0..n_paths).map(|_| {
        normal.fill_slice(z.as_slice_mut().expect("contiguous"));
        let up = payoff(&z);
        z.mapv_inplace(|v| -v);
        (up + payoff(&z)) / two
    }))
}
```

Note `n_samples: n_paths`, not `2 * n_paths`: a pair counts as one
sample of the averaged estimator, which is what makes the standard
error comparable to plain MC at the same `n_samples`.

Negate the draw in place between the two payoff calls rather than
building `−z` in a second array: in `estimate_par`, where each path
draws its own array, the second allocation took a third of the time
on the one-normal payoff of `benches/mc_antithetic.rs`.

Antithetic works **only** when the payoff is monotonic in `z`. For
strangles / digitals, antithetic can *increase* variance — always
include the variance-reduction reference test (§7).

## 3. Control variate — when you know `E[Y]`

Pick a control `Y(path)` whose mean `E[Y]` is known analytically and
which has high correlation with the payoff `f(path)`. Then:

```rust
estimator(f) = sample_mean(f) - β * (sample_mean(Y) - E[Y])
where β = Cov(f, Y) / Var(Y)
```

The optimal `β` minimises variance. Textbook practice is to estimate it
on an independent pilot run and apply it to the production paths, so the
coefficient is uncorrelated with the sample it multiplies.

**The shipped `control_variates::estimate` does not do that** — it
takes `(n_paths, dim, payoff, control, control_mean)` in one call and
estimates `c*` from the same sample it then corrects. That introduces a
small `O(1/n)` bias, which is the standard trade-off (Glasserman §4.1
discusses it) but is worth knowing before you cite this module as the
pattern for a bias-sensitive application. If you add a technique with
the same structure, either follow suit and document the bias, or take a
separate pilot count and document that instead.

For European options under GBM, the natural control is the GBM
terminal price itself: `Y = S_T - K e^{-rT}`, whose mean is known.

## 4. Quasi-MC — Halton / Sobol

Replace the pseudo-random draw with a deterministic low-discrepancy
sequence. Both generators are **in-tree**, in `stochastic_rs_distributions::qmc` — there is no
`sobol_rs` dependency:

```rust
use stochastic_rs_distributions::qmc::SobolSeq;   // or stochastic_rs_distributions::qmc::HaltonSeq

let sobol = SobolSeq::new(dim);           // dim-dimensional sequence
let u = sobol.sample::<f64>(n_points);    // Array2<f64>, shape (n_points, dim)
// map each u through the inverse normal CDF, then evaluate the payoff
```

Both types share the same three-method surface: `new(n_dims)`,
`sample::<T>(n_points) -> Array2<T>`, `n_dims()`.

QMC integration error scales like `(log N)^d / N` rather than
`N^{-1/2}`, so for smooth integrands and small d the convergence is
much faster. Only the dimension `d` is set by the path discretisation
— a 100-step Euler scheme is d = 100, which Sobol handles up to d ≈
1000 reasonably well.

## 5. MLMC — multilevel for path-dependent payoffs

For path-dependent payoffs (Asian, lookback) where the discretisation
introduces O(h^α) bias, MLMC combines coarse + fine levels:

```
E[P_∞] ≈ E[P_0] + Σ_l E[P_l - P_{l-1}]
```

with `P_l` evaluated on `2^l` time steps. The number of paths
decreases geometrically with level. See `mc/mlmc.rs` for the workspace
implementation. It follows Giles (2008), *Operations Research* 56(3),
607-617 (DOI 10.1287/opre.1070.0496): the allocation is its eq. (12),
`N_l = ⌈2ε⁻² √(V_l/C_l) Σ√(V_k C_k)⌉`, where `V_l` is the variance of one
level sample, estimated per level as the `n − 1` sample variance (the paper
leaves the denominator open); Giles (2015) has the algorithmic details.

## 6. Common Random Numbers (CRN)

For Greeks via finite differences (delta = `(P(S+h) - P(S-h)) / 2h`),
share the *same* random draws between the bumped and base pricers.
This is the foundation of the single-pass `greeks()` MC override (see
`greeks-pattern` SKILL).

```rust
let z = sample_terminal_normals(seed, n_paths, n_steps);
let p_base = price_with_normals(s,     z.view());
let p_up   = price_with_normals(s + h, z.view());   // SAME z!
let delta  = (p_up - p_base) / h;
```

Without CRN, the finite-difference estimator's variance is the *sum*
of two independent sample variances; with CRN, it reduces to the
variance of the difference, often by a factor of 100×.

## 7. Mandatory test: variance-reduction factor

```rust
#[test]
fn antithetic_reduces_variance() {
    let plain = plain_mc_estimate(10_000, dim, &payoff, &Deterministic::new(1));
    // same draw budget
    let anti  = antithetic::estimate(5_000, dim, &payoff, &Deterministic::new(2));
    let factor = plain.std_err / anti.std_err;              // no vr_factor method
    assert!(
        factor > 1.5,
        "antithetic should reduce std_err by >=1.5x, got {factor}"
    );
}
```

Compute the ratio explicitly — `McEstimate` has no `vr_factor`. The
threshold (1.5x here) should be conservative but high enough that the
test fails if the technique was wired backward.

Pin the seed with `&Deterministic::new(s)`: every shipped estimator takes
one, so the test is deterministic. Still choose a threshold with margin, so
that another seed passes it too.

## 8. Anti-patterns

- **Do not** return a raw `f64` mean without a stderr. Always
  `McEstimate<T>`.
- **Do not** compute the variance by hand (`sum_sq / n − mean²`, or a
  per-estimator two-pass loop). Route the per-path values through
  `estimate_from_samples` (see §1).
- **Do not** apply antithetic to discontinuous payoffs (digital
  options, indicator functions). Variance can go up.
- **Do not** silently reuse one sample for both the control-variate
  coefficient and the estimate without saying so. The shipped
  `control_variates::estimate` does exactly that and accepts the
  `O(1/n)` bias; if you copy the shape, document it (§3). If you need
  an unbiased estimator, draw an independent pilot.
- **Do not** mix MC and QMC randomness in the same estimator without
  a randomised-QMC scheme. Plain Sobol mixed with a plain pseudo-random
  draw produces neither MC convergence nor QMC convergence.
- **Do not** use `StdRng` or `rand_distr::StandardNormal` in an
  estimator. `dev-rules` §7a reserves them for `benches/`; draw from a
  `Simd*` distribution seeded from the estimator's `seed`, never from the
  thread-local `T::normal_array`.
- **Do not** skip the variance-reduction test (§7). It's the only
  check that the technique is wired the right way around.

## 9. Reference impls

The `mc/` module is eight files under
`stochastic-rs-stochastic/src/mc/`:

- `mod.rs` — `McEstimate<T>`, the shared `estimate_from_samples`
  accumulator and the module re-exports. Start here.
- `antithetic.rs` — `estimate` / `estimate_par`; the template for a new
  technique's signature.
- `control_variates.rs` — single control variate; see §3 on its
  coefficient estimation.
- `importance_sampling.rs` — mean-shift tilt, takes `shift: &Array1<T>`.
- `stratified.rs` — `stratified_normals_1d(n, seed)` and
  `stratified_normals(n_samples, dim, seed)`; the strata arithmetic runs in
  `f64` whatever `T` is.
- `welford.rs` — `Welford` (re-exported as `mc::Welford`) and the
  crate-private `par_welford_seeded` fold of §1.
- `brownian_bridge_qmc.rs` — Brownian paths from a Sobol sequence; the generators `SobolSeq` and
  `HaltonSeq` are in `stochastic_rs_distributions::qmc`, not here.
- `mlmc.rs` — `Mlmc::new(epsilon, l_min, l_max, n0)` (`n0 ≥ 2`, a level
  variance needs two samples) + `estimate(level_sampler) -> MlmcResult<T>`;
  note it returns its own result type, not `McEstimate`. Its per-level
  mean and variance come from `mc::Welford`.
- Longstaff–Schwartz is not here: it is quant's
  `stochastic_rs_quant::pricing::BermudanLsmPricer`.

## Related SKILLs

- `greeks-pattern` — uses CRN for the single-pass `greeks()` override.
- `add-diffusion-process` — produces the underlying paths; the seed is
  the constructor's last parameter, and CRN depends on `Clone`
  snapshotting it.
- `feature-flag-management` — if a new technique needs a feature gate.
- `bench-writing` — variance-reduction factor is a natural benchmark
  metric.
