[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-quant?style=flat-square)](https://crates.io/crates/stochastic-rs-quant)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-quant?style=flat-square)](https://docs.rs/stochastic-rs-quant/3.0.0-rc.7/)
![License](https://img.shields.io/crates/l/stochastic-rs-quant?style=flat-square)

# stochastic-rs-quant

Price derivatives, calibrate models to quotes, construct yield curves and
measure market and counterparty risk. See the [quantitative finance
guide](https://stochastic.rust-dd.com/docs/quant) for Rust and Python examples.

## Pricing and calibration

- **European options**. Black–Scholes–Merton, Black–76, Bachelier, Heston,
  jump diffusion and Lévy models. Fourier engines include Lewis, Gil–Pelaez,
  Carr–Madan, COS and the fractional FFT.
- **Exotics and early exercise**. Analytic and Monte Carlo barrier, cliquet,
  basket and rainbow pricers, autocallables, finite differences, CRR trees,
  the Snell envelope and Longstaff–Schwartz for Bermudan exercise.
- **Volatility models**. [Rough Heston](https://stochastic.rust-dd.com/docs/tutorials/rough-heston)
  with Padé, Adams and lifted characteristic functions, rough Bergomi by
  Monte Carlo, and Heston stochastic-local volatility with leverage estimated
  by particles or the forward Kolmogorov equation.
- **Greeks**. `BsmPricer` and `HestonPricer` report nine sensitivities.
  [Malliavin estimators](https://stochastic.rust-dd.com/docs/tutorials/malliavin-greeks)
  report supported sensitivities with Monte Carlo standard errors.
- **Calibration**. Fit option prices with Heston, SABR, SVJ, Lévy,
  double Heston, HKDE and BSM. Fit swaption grids with Hull–White,
  Black–Karasinski or G2++. Check the convergence flag and residuals before
  using a fitted model.
- **Volatility surfaces**. Invert prices to implied volatilities, fit SVI,
  SSVI, eSSVI and SABR smiles, check arbitrage constraints, and estimate
  Dupire local volatility and the implied density.

## Markets and risk

- **Rates and credit**. Bootstrap discount, forecast and hazard curves.
  Value bonds, swaps, caps, floors, swaptions, CMS and inflation contracts,
  CDS indices and CDO tranches.
- **Exposure**. Compute expected positive and negative exposures, potential
  future exposure and credit and funding adjustments. Start with a
  [Hull–White swap](https://stochastic.rust-dd.com/docs/tutorials/swap-cva)
  or provide simulated values for a
  [commodity forward](https://stochastic.rust-dd.com/docs/tutorials/commodity-forward-cva).
- **Portfolio and execution**. VaR, expected shortfall, performance ratios,
  drawdowns, portfolio optimization, factor models and strategy backtests,
  Almgren–Chriss execution and a price-time priority order book.

## Usage

Keep the Heston parameters on one pricer. Pass spot, strike, risk-free rate,
dividend yield and years to expiry on each query.

```rust
use stochastic_rs_quant::CallPut;
use stochastic_rs_quant::pricing::heston::HestonParams;
use stochastic_rs_quant::pricing::heston::HestonPricer;

let params = HestonParams::new(0.04, 2.0, 0.04, 0.3, -0.5);
let model = HestonPricer::new(params);
let CallPut { call, put, .. } = model.price_call_put(100.0, 100.0, 0.03, 0.0, 1.0);
let parity = 100.0 - 100.0 * (-0.03_f64).exp();
assert!((call - put - parity).abs() < 1e-8);
```

## Installation

The [`stochastic-rs` umbrella crate](https://github.com/rust-dd/stochastic-rs)
re-exports this crate as `stochastic_rs::quant`. To use the imports above,
depend on the pricing crate directly.

```toml
[dependencies]
stochastic-rs-quant = "=3.0.0-rc.7"
```

- [API reference](https://docs.rs/stochastic-rs-quant/3.0.0-rc.7/)
- [API stability and reproducibility](https://stochastic.rust-dd.com/docs/stability)
- [Tutorials](https://stochastic.rust-dd.com/docs/tutorials)

## License

MIT
