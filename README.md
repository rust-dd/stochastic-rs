![Build Workflow](https://github.com/rust-dd/stochastic-rs/actions/workflows/rust.yml/badge.svg)
[![Crates.io](https://img.shields.io/crates/v/stochastic-rs?style=flat-square)](https://crates.io/crates/stochastic-rs)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs?style=flat-square)](https://docs.rs/stochastic-rs/3.0.0-rc.7/)
[![Downloads](https://img.shields.io/crates/d/stochastic-rs?style=flat-square)](https://crates.io/crates/stochastic-rs)
[![PyPI](https://img.shields.io/pypi/v/stochastic-rs?style=flat-square&logo=pypi&logoColor=white)](https://pypi.org/project/stochastic-rs/)
![License](https://img.shields.io/crates/l/stochastic-rs?style=flat-square)
[![codecov](https://codecov.io/gh/rust-dd/stochastic-rs/graph/badge.svg)](https://codecov.io/gh/rust-dd/stochastic-rs)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21553307.svg)](https://doi.org/10.5281/zenodo.21553307)

# stochastic-rs

Simulate stochastic processes, price options and calibrate models, construct volatility surfaces and analyse time series in Rust or Python. The library also covers fixed income, credit, risk, copulas and experimental neural volatility models.

Simulation supports `f32` and `f64` on the CPU. Optional CUDA and Metal backends accelerate [supported process configurations](https://stochastic.rust-dd.com/docs/concepts/gpu-support). Python bindings use PyO3 and NumPy.

## Documentation

- [Quickstart](https://stochastic.rust-dd.com/docs/getting-started/quickstart) shows how to simulate an Ornstein–Uhlenbeck path, price a Heston option and estimate a Hurst exponent in both languages.
- [Rust traits](https://stochastic.rust-dd.com/docs/concepts/traits) and [Python bindings](https://stochastic.rust-dd.com/docs/python) explain imports, sampling methods, array shapes and precision.
- [Tutorials](https://stochastic.rust-dd.com/docs/tutorials) cover [Heston calibration](https://stochastic.rust-dd.com/docs/tutorials/heston), [Hurst estimation](https://stochastic.rust-dd.com/docs/tutorials/hurst-exponent), [SVI and SSVI surfaces](https://stochastic.rust-dd.com/docs/tutorials/svi-volatility-surface) and [CUDA in Colab](https://stochastic.rust-dd.com/docs/tutorials/gpu-paths-on-colab).
- [Comparison with QuantLib and RustQuant](https://stochastic.rust-dd.com/docs/comparison) and [migration from 2.x](https://stochastic.rust-dd.com/docs/migration) cover API differences.

## Rust crates

The `stochastic-rs` umbrella crate exposes the six core libraries and optionally `stochastic-rs-ai`. The [workspace guide](https://stochastic.rust-dd.com/docs/getting-started/workspace-layout) lists their dependencies and the separate Python and Metal build crates.

| Crate | Contents |
|---|---|
| `stochastic-rs-core` | [Random streams and seeding](https://stochastic.rust-dd.com/docs/concepts/seeding) with `Deterministic` and `Unseeded` |
| `stochastic-rs-distributions` | [SIMD samplers](https://stochastic.rust-dd.com/docs/distributions), special functions and distribution queries where implemented |
| `stochastic-rs-stochastic` | [131 processes](https://stochastic.rust-dd.com/docs/processes) including diffusions, jumps, short rates, fractional noise and rough volatility |
| `stochastic-rs-copulas` | [15 bivariate and 6 multivariate copulas](https://stochastic.rust-dd.com/docs/copulas), vine fitting and goodness-of-fit tests |
| `stochastic-rs-stats` | [Estimators and tests](https://stochastic.rust-dd.com/docs/stats) for Hurst exponents, diffusions, stationarity, cointegration, realised volatility and extreme values |
| `stochastic-rs-quant` | [Pricing and calibration](https://stochastic.rust-dd.com/docs/quant), surfaces, curves, credit, XVA and market microstructure |
| `stochastic-rs-ai` | [Experimental neural volatility surrogates](https://stochastic.rust-dd.com/docs/ai) and calibration with the `ai` feature |

## Installation

### Rust

Use Rust 1.89 or newer. On x86-64, building `stochastic-rs-ai` or enabling the `ai` feature requires Rust 1.94 or newer.

```toml
[dependencies]
stochastic-rs = "=3.0.0-rc.7"
```

The default build uses the CPU. The `metal` feature targets Apple Silicon and includes a kernel library built for macOS 15. Hardware tests run on macOS 27. Earlier macOS releases are unverified. The `accelerate` feature uses Apple's CPU libraries on macOS. See [Rust installation](https://stochastic.rust-dd.com/docs/getting-started/installation-rust) and [feature flags](https://stochastic.rust-dd.com/docs/concepts/feature-flags) for platform requirements.

### Python

```bash
python -m pip install stochastic-rs==3.0.0rc7
```

Use Python 3.11 or newer. The published CPU wheels target Linux x86-64 and ARM64, macOS on Apple Silicon and Windows x86-64. [Build from source](https://stochastic.rust-dd.com/docs/getting-started/installation-python#build-from-source) for CUDA, Metal, Accelerate or the experimental neural surrogates.

## API stability

The [stability policy](https://stochastic.rust-dd.com/docs/stability) covers the public Rust and Python APIs, toolchain support and numerical changes for stable 3.x releases. Release candidates can change. The `ai` and `ai-metal` features and `stochastic-rs-ai` are experimental. For an exact replay of built-in process paths, use `Deterministic` on `Cpu` with the same build, target, floating-point type, inputs, seed state, call order and path count. Any callbacks must also be deterministic. A compatible upgrade can change a seeded path or the last digits of a fit.

### Public dependencies

Use the umbrella's re-exports of `ndarray`, `num_complex`, `num_traits`, `rand` and `jiff` to match types in public signatures. After 3.0 stabilises, an incompatible upgrade of one of these dependencies requires a new major release of `stochastic-rs`. The hidden `wide` vector types used by the SIMD kernels are implementation details.

```rust
use stochastic_rs::ndarray::Array1;
use stochastic_rs::prelude::*;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::process::bm::Bm;

fn total(path: &Array1<f64>) -> f64 {
    path.sum()
}

fn main() {
    let path = Bm::<f64>::new(16, Some(1.0), Unseeded).sample();
    assert!(total(&path).is_finite());
}
```

## Quickstart

```rust
use stochastic_rs::prelude::*;
use stochastic_rs::quant::pricing::heston::HestonParams;
use stochastic_rs::quant::pricing::heston::HestonPricer;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::diffusion::ou::Ou;

fn main() {
    // Simulate 1,000 observations over one year.
    let ou = Ou::<f64, _>::new(2.0, 0.0, 1.0, 1_000, Some(0.0), Some(1.0), Deterministic::new(42));
    let path = ou.sample();
    println!("OU path points: {}", path.len());

    // Price a European call and put with the same model parameters.
    let params = HestonParams::new(0.04, 2.0, 0.04, 0.3, -0.5);
    let pricer = HestonPricer::new(params);
    // Supply spot, strike, interest rate, dividend yield and time to expiry.
    let pair = pricer.price_call_put(100.0, 100.0, 0.03, 0.0, 1.0);
    println!("call={:.4}, put={:.4}", pair.call, pair.put);
}
```

```python
import stochastic_rs as srs

# One mean-reverting Ornstein–Uhlenbeck path.
path = srs.Ou(2.0, 0.0, 1.0, 1000, x0=0.0, t=1.0, seed=42).sample()
assert path.shape == (1000,)

# Price a European call and put with the same model parameters.
pricer = srs.HestonPricer(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
call, put = pricer.call_put(s=100, k=100, r=0.03, q=0.0, tau=1.0)
print(f"call={call:.4f}, put={put:.4f}")
```

Both Heston examples give `call=9.2450, put=6.2896`.

For GPU sampling in Rust, select a backend such as `.on::<Metal>()` on an `f32` process, then call `probe()` to check the device. In a Python build with the Metal feature, pass `device="metal", dtype="f32"` to a supported process. Check `device_fallback()` to see whether the configuration requires host sampling. The [support matrix](https://stochastic.rust-dd.com/docs/concepts/gpu-support) and [Colab notebooks](https://github.com/rust-dd/stochastic-rs/tree/main/notebooks) cover hardware requirements and example runs.

## Benchmarks

The [benchmarks page](https://stochastic.rust-dd.com/docs/benchmarks) reports hardware, workloads and timings for process sampling, distribution draws and batched inference. Run the Criterion suites under `benches/` on your target machine to compare backends.

## Citing

Use the [concept DOI](https://doi.org/10.5281/zenodo.21553307) to cite the project. For a specific release, use its version DOI from [`CITATION.cff`](https://github.com/rust-dd/stochastic-rs/blob/main/CITATION.cff).

## Contributing

See [contributing](https://stochastic.rust-dd.com/docs/contributing) for development checks and guides. Report bugs on [GitHub](https://github.com/rust-dd/stochastic-rs/issues) and follow the [security policy](https://github.com/rust-dd/stochastic-rs/blob/main/SECURITY.md) for private vulnerability reports.

## License

MIT — see [LICENSE](https://github.com/rust-dd/stochastic-rs/blob/main/LICENSE).
