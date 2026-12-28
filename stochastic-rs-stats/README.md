[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-stats?style=flat-square)](https://crates.io/crates/stochastic-rs-stats)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-stats?style=flat-square)](https://docs.rs/stochastic-rs-stats/3.0.0-rc.7/)
![License](https://img.shields.io/crates/l/stochastic-rs-stats?style=flat-square)

# stochastic-rs-stats

Estimate stochastic process parameters from observations, test time-series
models and measure volatility and tail risk. The
[statistics guide](https://stochastic.rust-dd.com/docs/stats) compares
estimators by their inputs and shows Rust and Python examples.

## Estimation and testing

- **Diffusions**. Fit a one-dimensional model by maximum likelihood with
  an exact transition density where available or one of six approximations.
  For OU and CIR, use Gaussian quasi-likelihood or random-walk Metropolis.
  CIR also supports generalized method of moments.
- **Stochastic volatility**. Estimate Heston parameters from price and
  variance observations with NMLE or PMLE, or [filter variance from prices
  alone](https://stochastic.rust-dd.com/docs/tutorials/heston#estimate-from-prices-alone).
  Particle likelihood fits a discrete-time log-variance model to returns.
  Kalman quasi-likelihood uses block realized variance.
- **Roughness and memory**. Compare rescaled range, DFA, GPH, wavelet,
  variations, Higuchi and variogram estimates. Fit fractional OU parameters
  by filtered, central or power variations.
- **Realized measures**. Compute realized variance, bipower variation,
  realized kernels, pre-averaging and two-scale estimates. Locate jumps
  with Lee–Mykland or test an interval with BNS. Forecast with HAR-RV or EWMA.
- **Returns and extremes**. Fit GARCH, GJR-GARCH and EGARCH by Gaussian
  quasi-likelihood. Fit Johnson SU, Hansen skew-t and variance gamma to
  returns, or estimate tail risk with Hill, GPD excesses and GEV block maxima.
- **Time series**. Test unit roots, stationarity, regression stability,
  cointegration, Granger causality and serial dependence. Estimate VECMs,
  hidden Markov models and changepoints. Filtering includes particle and
  unscented Kalman filters.
- **Distribution checks**. Test normality with Jarque–Bera, Anderson–Darling
  or Shapiro–Francia. Test a fully specified distribution with
  Kolmogorov–Smirnov or Pearson chi-square. The crate also provides Gaussian
  kernel density estimation, sample quantiles and periodograms.

## Usage

Fractional Gaussian noise already consists of increments. Disable the
rescaled-range estimator's default differencing to avoid differencing twice.

```rust
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stats::hurst::HurstEstimator;
use stochastic_rs_stats::hurst::rs::RescaledRange;
use stochastic_rs_stochastic::noise::fgn::Fgn;
use stochastic_rs_stochastic::traits::ProcessExt;

let path = Fgn::<f64, _>::new(0.3, 4096, Some(1.0), Deterministic::new(42)).sample();
let estimator = RescaledRange::default().with_take_differences(false);
let est = estimator.estimate(path.view()).expect("a path long enough to estimate");
assert!((est.hurst - 0.3).abs() < 0.1);
```

For the roughness of latent volatility, aggregate intraday returns into
daily realized variances and pass their logarithms to `hurst::whittle::Whittle::fit`.
The [Hurst tutorial](https://stochastic.rust-dd.com/docs/tutorials/hurst-exponent)
explains how the choice of input affects the estimate.

## Installation

The [`stochastic-rs` umbrella crate](https://github.com/rust-dd/stochastic-rs)
re-exports this crate as `stochastic_rs::stats`. The example uses direct
dependencies on the estimator, process and seed crates.

```toml
[dependencies]
stochastic-rs-stats = "=3.0.0-rc.7"
stochastic-rs-stochastic = "=3.0.0-rc.7"
stochastic-rs-core = "=3.0.0-rc.7"
```

- [API reference](https://docs.rs/stochastic-rs-stats/3.0.0-rc.7/)
- [API stability and reproducibility](https://stochastic.rust-dd.com/docs/stability)
- [Tutorials](https://stochastic.rust-dd.com/docs/tutorials)

## License

MIT
