[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-ai?style=flat-square)](https://crates.io/crates/stochastic-rs-ai)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-ai?style=flat-square)](https://docs.rs/stochastic-rs-ai)
![License](https://img.shields.io/crates/l/stochastic-rs-ai?style=flat-square)

# stochastic-rs-ai

**Neural-network volatility surrogates**

> **Experimental.** This crate is outside the stability promise of stochastic-rs 3.x: its API, the saved-model format and the candle types in its signatures (`Device`) can change in any release. It ships no pretrained weights.

Trained networks that replace an expensive pricing routine with a
sub-millisecond forward pass.

## What is in it

- **Surrogates** — Heston, one-factor Bergomi and rough Bergomi implied
  volatility surfaces on one fixed grid of 11 strikes and 8 maturities
  (`volatility::grid`).
- **`StochVolModelSpec`** — the contract shared by every surrogate: the parameter box and the
  strike-maturity grid.
- **Training** — gzip-npy training set loading, a candle-backed network with
  its input and output scaling built in, and a train / save / load round trip.
  `HestonNn::new(&device, &Deterministic::new(7))` reproduces the initial weights.
  `TrainConfig::default().with_random_seed(Deterministic::new(42))` also fixes the split and
  shuffle for each run. GPU reductions can still vary across runs.
- **Calibration** — with the `quant` feature, Levenberg–Marquardt on the
  network's exact Jacobian, behind quant's `Calibrator` trait.

With the `quant` feature, `predict_implied_vol_surface` returns quant's `ImpliedVolSurface`:
pass the spot and one forward per maturity, and the strikes come back ascending. The grid travels
on `StochVolModelSpec` (`strikes` as `K/S0` in the network's column order, `maturities` ascending);
the shipped Heston set's `strikes` descend from 2 to 2/3 (indexed by `S0/K`), the Bergomi sets'
ascend from 0.5 to 1.5. The calibrators take such a surface back through
`from_surface(&model, &surface, spot)`, which checks both axes against the grid and puts the
columns in the network's order; `new(&model, market)` takes the flat vector already in that order.

## Training data

`TrainConfig::with_device_data_budget_bytes` limits the space for input rows,
targets and shuffle indices on the device. The default is 64 MiB. Training
streams batches when the full dataset would exceed the budget, and evaluates
training and validation errors in batches on either path. One batch must
fit in the budget. Weights, optimizer state and activations need additional
space. A failed fit leaves the previous weights and scaler intact.

The three gzip-npy training sets the tests use (about 52 MB, in `tests/data`) are
copies of [amuguruza/NN-StochVol-Calibrations](https://github.com/amuguruza/NN-StochVol-Calibrations/tree/master/Data)
(MIT, © 2019 Aitor Muguruza; licence text in `tests/data/LICENSE`). They live in the
repository, not in the crates.io package. The Heston set is indexed by inverse moneyness; see
`volatility::heston::STRIKES`.

## Requirements

Use Rust 1.94 or newer on x86-64. Candle 0.11.1 calls `__cpuid_count` outside an
`unsafe` block, which older compilers reject. The [upstream fix](https://github.com/huggingface/candle/pull/4097)
is pending release. Other targets, including Apple Silicon, require Rust 1.89 or newer.

## Usage

Enable through the umbrella crate:

```toml
[dependencies]
stochastic-rs = { version = "=3.0.0-rc.7", features = ["ai"] }
```

## Part of stochastic-rs

This crate is one of the sub-crates of
[**stochastic-rs**](https://github.com/rust-dd/stochastic-rs). Most users
should depend on the umbrella crate, which re-exports everything:

```toml
[dependencies]
stochastic-rs = "=3.0.0-rc.7"
```

Depend on `stochastic-rs-ai` directly only when you want this slice and nothing else.

- Documentation: [stochastic.rust-dd.com](https://stochastic.rust-dd.com)
- [API stability and reproducibility](https://stochastic.rust-dd.com/docs/stability)
- Tutorials: [stochastic.rust-dd.com/docs/tutorials](https://stochastic.rust-dd.com/docs/tutorials)
- API reference: [docs.rs/stochastic-rs-ai](https://docs.rs/stochastic-rs-ai)

## License

MIT
