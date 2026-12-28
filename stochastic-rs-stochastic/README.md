[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-stochastic?style=flat-square)](https://crates.io/crates/stochastic-rs-stochastic)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-stochastic?style=flat-square)](https://docs.rs/stochastic-rs-stochastic/3.0.0-rc.7/)
![License](https://img.shields.io/crates/l/stochastic-rs-stochastic?style=flat-square)

# stochastic-rs-stochastic

All [131 processes](https://stochastic.rust-dd.com/docs/processes) implement
`ProcessExt<T>` for `f32` and `f64`. Use `sample()` for one path, `sample_par(m)`
for an ordered batch or `sample_map(m, f)` for one result per path.

## Model families

- **Diffusions** — GBM, OU, CIR, CEV, CKLS, Jacobi, Ait-Sahalia, Pearson,
  Verhulst, Kimura, three-halves, and their fractional counterparts.
- **Jump processes** — Merton, Kou, Bates, CGMY, KoBoL, variance gamma,
  NIG, bilateral gamma, Hawkes and multivariate Hawkes, compound Poisson.
- **Stochastic volatility** — Heston (several schemes), double Heston,
  multifactor Heston, SABR, multifactor SABR, Bergomi, rough Bergomi,
  fractional Heston, BNS, SVCGMY, HKDE.
- **Rough / fractional** — fBM, fGN, Riemann-Liouville variants, Volterra
  kernels, and a Markovian lift for rough volatility.
- **Interest rates** — Vasicek, Hull-White (1F/2F), Ho-Lee, CIR (1F/2F),
  HJM, LMM with drift coupling, Duffie-Kan, Wu-Zhang, ADG.
- **Monte Carlo** — antithetic, control variates, stratified sampling,
  importance sampling, MLMC.

The CPU sampler is the default. Enable `cuda`, `metal` or `accelerate` and
select a backend with `.on::<B>()`. Metal requires `f32`. Accelerate uses
Apple's CPU libraries. A process can fall back to the host for unsupported
configurations. Check `device_fallback()` before timing a GPU run.
See [GPU support](https://stochastic.rust-dd.com/docs/concepts/gpu-support).

## Usage

```rust
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_stochastic::diffusion::ou::Ou;
use stochastic_rs_stochastic::traits::ProcessExt;

let ou = Ou::<f64>::new(2.0, 0.0, 1.0, 1_000, Some(0.0), Some(1.0), Unseeded);
let path = ou.sample();          // Array1<f64>, length 1000
let paths = ou.sample_par(512);  // 512 paths across Rayon workers
```

## Installation

The [`stochastic-rs` umbrella crate](https://github.com/rust-dd/stochastic-rs)
re-exports this crate. To use the imports shown above, depend on the component
crates directly.

```toml
[dependencies]
stochastic-rs-stochastic = "=3.0.0-rc.7"
stochastic-rs-core = "=3.0.0-rc.7"
```

- [API reference](https://docs.rs/stochastic-rs-stochastic/3.0.0-rc.7/)
- [API stability and reproducibility](https://stochastic.rust-dd.com/docs/stability)
- [Tutorials](https://stochastic.rust-dd.com/docs/tutorials)

## License

MIT
