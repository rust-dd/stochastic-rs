[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-copulas?style=flat-square)](https://crates.io/crates/stochastic-rs-copulas)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-copulas?style=flat-square)](https://docs.rs/stochastic-rs-copulas/3.0.0-rc.7/)
![License](https://img.shields.io/crates/l/stochastic-rs-copulas?style=flat-square)

# stochastic-rs-copulas

Use a copula to model dependence separately from each variable's marginal
distribution. To fit a model to observations, convert each column to ranks
with `gof::pseudo_observations`. Parametric fits require values strictly
inside `(0, 1)`.

## Copula families

- **Bivariate (`BivariateExt`)** — Gaussian, Student-t, Clayton, Frank,
  Gumbel, Joe, AMH, Plackett, FGM, Galambos, Hüsler-Reiss, Marshall-Olkin,
  BB1, BB7 and independence. Each provides a CDF, density, conditional
  quantile, Kendall’s tau and a sampler.
- **Multivariate (`MultivariateExt`)** — Gaussian, Student-t, C-vine,
  D-vine and nested Archimedean copulas. `RVine` wraps a C-vine or D-vine.
  The default build uses `faer` for linear algebra.
- **Empirical** — evaluate the empirical copula of a sample.
- **Process coupling** — `couple_marginals` maps copula draws through the
  empirical quantiles of two equally long input series. It resamples the
  series and does not preserve their temporal order.

## Usage

```rust
use stochastic_rs_copulas::bivariate::clayton::Clayton;
use stochastic_rs_copulas::traits::BivariateExt;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::Unseeded;

let c = Clayton::new(2.0);
let u = c.sample(10_000, &Unseeded).unwrap();
assert_eq!(u.shape(), &[10_000, 2]);

let from_tau = Clayton::from_tau(0.5).unwrap();
let v = from_tau.sample(10_000, &Deterministic::new(42)).unwrap();
assert_eq!(v.shape(), &[10_000, 2]);
```

A C-vine takes one row of `PairCopula` values per tree. A two-dimensional
vine has a single edge.

```rust
use stochastic_rs_copulas::multivariate::cvine::CVine;
use stochastic_rs_copulas::multivariate::dvine::PairCopula;
use stochastic_rs_copulas::traits::MultivariateExt;
use stochastic_rs_core::simd_rng::Deterministic;

let cv = CVine::new(2, vec![vec![PairCopula::Clayton { theta: 2.0 }]]).expect("a valid vine");
let draws = cv.sample(10_000, &Deterministic::new(42)).expect("a valid vine");
```

`fit` selects the structure and pair families from pseudo-observations.
Use `multivariate::fit::fit_vine` to set the candidate families and choose
AIC or BIC. See the [copula guide](https://stochastic.rust-dd.com/docs/copulas).

## Installation

The [`stochastic-rs` umbrella crate](https://github.com/rust-dd/stochastic-rs)
re-exports this crate. To use the imports shown above, depend on the component
crates directly.

```toml
[dependencies]
stochastic-rs-copulas = "=3.0.0-rc.7"
stochastic-rs-core = "=3.0.0-rc.7"
```

- [API reference](https://docs.rs/stochastic-rs-copulas/3.0.0-rc.7/)
- [API stability and reproducibility](https://stochastic.rust-dd.com/docs/stability)
- [Tutorials](https://stochastic.rust-dd.com/docs/tutorials)

## License

MIT
