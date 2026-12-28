[![PyPI](https://img.shields.io/pypi/v/stochastic-rs?style=flat-square&logo=pypi&logoColor=white)](https://pypi.org/project/stochastic-rs/)
[![Crates.io](https://img.shields.io/crates/v/stochastic-rs?style=flat-square)](https://crates.io/crates/stochastic-rs)
![License](https://img.shields.io/pypi/l/stochastic-rs?style=flat-square)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21553307.svg)](https://doi.org/10.5281/zenodo.21553307)

# stochastic-rs for Python

Simulate stochastic processes, price options, calibrate models, build
volatility surfaces and estimate parameters from data. The Python package
runs the [Rust implementations](https://crates.io/crates/stochastic-rs)
and accepts and returns NumPy arrays.

## Install

```bash
python -m pip install stochastic-rs==3.0.0rc7
```

Use Python 3.11 or newer. NumPy 1.26.4 or newer is the only required
runtime dependency. CPU wheels target Linux x86-64 and ARM64, macOS on
Apple Silicon and Windows x86-64. Standard
CPython uses the `cp311-abi3` wheel. Free-threaded CPython 3.14 uses
a separate `cp314t` binary.

## Quickstart

```python
import numpy as np
import stochastic_rs as sr

# Simulate 64 single-precision paths on a grid of 253 points.
process = sr.Gbm(mu=0.03, sigma=0.2, n=253, x0=100.0, t=1.0, seed=42, dtype=np.float32)
paths = process.sample_par(64)
assert paths.shape == (64, 253) and paths.dtype == np.float32
print("Mean terminal spot", paths[:, -1].mean())

# Use the same model for a single contract and a strip of strikes.
model = sr.HestonPricer(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
call, put = model.call_put(s=100, k=100, r=0.03, q=0, tau=1)
calls = model.price(100, np.array([90, 100, 110]), 0.03, 0, 1)
np.testing.assert_allclose(calls[1], call)
print("Calls", calls, "ATM put", put)

# Fractional Gaussian noise already consists of increments.
noise = sr.Fgn(hurst=0.3, n=4096, t=1.0, seed=7).sample()
estimate = sr.RescaledRange(take_differences=False).estimate(noise)
print("Estimated H", estimate.hurst)
```

`sample()` draws one path. For a fixed grid, `sample_par(m)` puts the
path index first. A Heston batch has shape `(m, 2, n)` for spot and
variance. A Poisson process with a time limit returns a list of arrival
arrays because the event counts may differ. For `CompoundCustom` and
`CompoundPoisson`, each path has three arrays. A batch with a fixed
number of jumps has shape `(m, 3, n + 1)`.

For a terminal payoff on the CPU, `Gbm`, `Ou` and `Cir` expose
`sample_terminal(m)`. For Heston use `sample_terminal_spot(m)`. Each returns
a vector of length `m`. On other backends, use `sample_par(m)` and select
the last observation.

Process samplers default to double precision. To replay a CPU process on
the same build and target, create a fresh sampler with the same parameters,
seed and precision. Repeat the same calls with the same batch sizes.
[Reproducibility](https://stochastic.rust-dd.com/docs/stability#8-replaying-a-simulation)
depends on the backend. Bivariate copulas take a seed on `sample(n, seed=...)`.

## What's available

| Area | Examples |
|---|---|
| Stochastic processes | `Gbm`, `Heston`, `RoughBergomi`, `RlHeston`, `Fbm`, `Cir`, `HullWhite`, `Merton`, `Hawkes` |
| Option pricing | `BsmPricer`, `HestonPricer`, `SabrPricer`, `Merton1976Pricer`, `HestonFourier`, `CgmyFourier`, `CosEngine` |
| Yield curves | `DiscountCurve`, `NelsonSiegel`, `Svensson` |
| Calibration | `HestonCalibrator`, `SabrCalibrator`, `SviCalibrator`, `SsviCalibrator`, `RBergomiCalibrator` |
| Estimation | `FukasawaHurst`, `RescaledRange`, `GarchFit`, `HestonMle` |
| Distributions | `Normal`, `AlphaStable`, `NormalInverseGauss`, `VarianceGamma`, `PoissonDistribution` |
| Copulas | `Clayton`, `Gumbel`, `Frank`, `fit_vine` |

See `sr.__all__` for the names in your installation. The
[Python guide](https://stochastic.rust-dd.com/docs/python) explains array
shapes, pricing and device selection. Try the tutorials on
[Heston simulation and calibration](https://stochastic.rust-dd.com/docs/tutorials/heston),
[estimating the Hurst exponent](https://stochastic.rust-dd.com/docs/tutorials/hurst-exponent)
or [fitting SVI and SSVI surfaces](https://stochastic.rust-dd.com/docs/tutorials/svi-volatility-surface).

## Optional backends

For CUDA, Metal, Accelerate or neural surrogates, build from source in a
virtual environment at the repository root. Use Rust 1.89 or newer, or
1.94 or newer for `ai` on x86-64. To build the CUDA sampling backend, run

```bash
python -m pip install "maturin>=1.12.1,<2" "numpy>=1.26.4"
maturin develop --release --features cuda
```

The CUDA sampling backend builds without the toolkit. At runtime it
requires an NVIDIA driver and NVRTC, plus cuFFT for FFT-based models.
Use `sr.probe_device("cuda")` to open the GPU and inspect its precisions,
then pass `device="cuda"` to a supported process. Check `device_fallback()`
before timing a batch. Some configurations sample on the host.

Other feature names are `metal`, `accelerate` and `ai`. Metal sampling
requires Apple Silicon and `dtype="f32"`. See the
[source build instructions](https://stochastic.rust-dd.com/docs/getting-started/installation-python)
or the [Colab GPU tutorial](https://stochastic.rust-dd.com/docs/tutorials/gpu-paths-on-colab).

Wheels include type declarations for their enabled features. The `ai`
feature adds experimental [volatility surrogates](https://stochastic.rust-dd.com/docs/ai).
The sampling features `cuda` and `metal` do not enable GPU training.
The surrogate models' `train` method accepts
`device_data_budget_bytes` (64 MiB by default). Training streams batches
when the full dataset exceeds this budget. Allow space for at least one
batch of inputs and targets, plus separate space for the network, optimizer
and activations.

## Links

- [Documentation](https://stochastic.rust-dd.com/docs/python)
- [Comparison with QuantLib and RustQuant](https://stochastic.rust-dd.com/docs/comparison)
- [Source code](https://github.com/rust-dd/stochastic-rs)
- [Rust crate](https://crates.io/crates/stochastic-rs)
- [Project DOI](https://doi.org/10.5281/zenodo.21553307)

## License

MIT
