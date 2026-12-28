[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-ai?style=flat-square)](https://crates.io/crates/stochastic-rs-ai)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-ai?style=flat-square)](https://docs.rs/stochastic-rs-ai/3.0.0-rc.7/)
![License](https://img.shields.io/crates/l/stochastic-rs-ai?style=flat-square)

# stochastic-rs-ai

Train a neural network to approximate an implied volatility surface for
Heston, one-factor Bergomi or rough Bergomi. The trained network can
evaluate a batch of parameter vectors or supply a Jacobian for calibration.
The crate includes no pretrained weights.

> **Experimental.** The API, saved-model format and Candle types in public
> signatures can change in any release. See the [stability policy](https://stochastic.rust-dd.com/docs/stability).

## Installation

Use Rust 1.94 or newer on x86-64. The workspace's Candle 0.11.1 dependency
uses `__cpuid_count` in a way that older compilers reject. The minimum
Rust version on other targets is 1.89.

To use the networks and calibration through `stochastic_rs::ai`, enable
the umbrella crate's `ai` feature.

```toml
[dependencies]
stochastic-rs = { version = "=3.0.0-rc.7", features = ["ai"] }
```

For a direct dependency, enable `quant` to add surrogate calibration and
conversion to `ImpliedVolSurface`. Omit that feature for training and raw
predictions alone.

```toml
[dependencies]
stochastic-rs-ai = { version = "=3.0.0-rc.7", features = ["quant"] }
```

## Inputs and outputs

Each model maps one parameter vector to 88 implied volatilities. The
eight maturity blocks each contain 11 strikes. Use the model's `STRIKES`
array for the ratios of strike to spot in network order.

| Model | Input order | Strike ratios |
|---|---|---|
| `volatility::heston::HestonNn` | `v0, rho, sigma, theta, kappa` | Descending from 2 to 2/3 |
| `volatility::one_factor::OneFactorNn` | `xi0, nu, beta, rho` | Ascending from 0.5 to 1.5 |
| `volatility::rbergomi::RBergomiNn` | `xi0, nu, rho, H` | Ascending from 0.5 to 1.5 |

`predict_surface` returns one flat vector. `predict_surfaces` returns
one vector per input row. With `quant`, `predict_implied_vol_surface`
takes a spot and a forward per maturity and returns ascending strikes.
For calibration, `from_surface(&model, &surface, spot)` checks both axes
and reorders the columns. The flat input to `new(&model, market)` must
already be in network order.

## Training

The [repository's training data](https://github.com/rust-dd/stochastic-rs/tree/main/stochastic-rs-ai/tests/data)
come from [NN-StochVol-Calibrations](https://github.com/amuguruza/NN-StochVol-Calibrations/tree/master/Data)
(MIT, © 2019 Aitor Muguruza). The three gzip-compressed NumPy arrays
are excluded from the crates.io package. Read them with
`volatility::common::load_trainset_gzip_npy`.

The constructor seed controls the initial weights and biases.
`TrainConfig::with_random_seed` controls the split and shuffle. To repeat
a CPU training run, start from a fresh model with the same build, data,
seeds and configuration. GPU reductions can vary across runs.

`TrainConfig::with_device_data_budget_bytes` limits the memory used by
training inputs, targets and shuffle buffers. The default is 64 MiB.
Training streams batches when the full data and buffers exceed that budget.
One batch must fit. Weights, optimiser state and activations need additional
space. A failed fit leaves the previous weights and scaler intact.

The reported training and validation errors use standardised target units.
For an accuracy check in volatility units, compare predictions on held-out
parameters with a reference pricer. The [surrogate guide](https://stochastic.rust-dd.com/docs/ai)
covers training, save/load, calibration and device selection. See the
[API reference](https://docs.rs/stochastic-rs-ai/3.0.0-rc.7/) and
[batched inference benchmarks](https://stochastic.rust-dd.com/docs/benchmarks#cpu-path-and-inference-benchmarks)
for details.

## License

MIT
