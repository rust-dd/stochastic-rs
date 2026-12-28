[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-distributions?style=flat-square)](https://crates.io/crates/stochastic-rs-distributions)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-distributions?style=flat-square)](https://docs.rs/stochastic-rs-distributions/3.0.0-rc.7/)
![License](https://img.shields.io/crates/l/stochastic-rs-distributions?style=flat-square)

# stochastic-rs-distributions

The crate provides 35 `Simd*` probability laws and `ComplexDistribution`,
which draws real and imaginary parts from separate laws. Continuous scalar
laws support `f32` and `f64`. Count distributions return integers.

On macOS, the optional `accelerate` feature uses Apple vForce for bulk
`SimdLogNormal`, `SimdPareto` and `SimdWeibull` draws. It also enables SME on
compatible Apple silicon and BLAS as a fallback for large `SimdWishart` draws.

On x86-64, large Wishart draws automatically use AVX-512F or AVX2 with FMA
when available. Both platforms use tiled products for compatible dimensions
of 64 or more. Other sizes retain the BLAS or portable implementation.
The random stream advances identically, but rounding can differ across kernels.

## Sampling and analytics

- [Choose a distribution](https://stochastic.rust-dd.com/docs/distributions)
  by support, tail behaviour or sampling method.
- `DistributionExt` provides density or probability mass, CDF, quantile,
  transforms and moments for 32 scalar laws. Methods return `None` for an
  unavailable calculation. A defined method can return `Some(f64::NAN)`
  for a nonexistent moment, such as the Cauchy mean.
- `SimdDirichlet` and `SimdWishart` return vectors and matrices. Both have
  `log_pdf` methods. `SimdNonCentralChiSquared` takes the noncentrality
  parameter at each draw through `sample_ncp`.
- `qmc` provides Halton and Sobol sequences, including a scrambled Sobol
  generator. The Joe–Kuo direction table supports 21,201 dimensions.
  Its BSD-3-Clause notice ships in `src/qmc/JOE_KUO_LICENSE`.

## Usage

```rust
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(42));
let mut xs = vec![0.0; 10_000];
dist.fill_slice(&mut xs);            // amortised SIMD fill
```

For a single draw from a shared `rand` generator, import the `Distribution`
trait alongside the law and generator.

```rust
use rand::distr::Distribution;
use stochastic_rs_core::simd_rng::SimdRng;
use stochastic_rs_distributions::normal::SimdNormal;

let mut rng = SimdRng::from_seed(42);
let law = SimdNormal::<f64>::new(0.0, 1.0);
let z = law.sample(&mut rng);
assert!(z.is_finite());
```

## Installation

The [`stochastic-rs` umbrella crate](https://github.com/rust-dd/stochastic-rs)
re-exports this crate. To run both examples with the imports above, use
the following dependencies.

```toml
[dependencies]
rand = "0.10.3"
stochastic-rs-distributions = "=3.0.0-rc.7"
stochastic-rs-core = "=3.0.0-rc.7"
```

- [API reference](https://docs.rs/stochastic-rs-distributions/3.0.0-rc.7/)
- [API stability and reproducibility](https://stochastic.rust-dd.com/docs/stability)
- [Tutorials](https://stochastic.rust-dd.com/docs/tutorials)

## License

MIT
