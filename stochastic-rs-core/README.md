[![Crates.io](https://img.shields.io/crates/v/stochastic-rs-core?style=flat-square)](https://crates.io/crates/stochastic-rs-core)
[![docs.rs](https://img.shields.io/docsrs/stochastic-rs-core?style=flat-square)](https://docs.rs/stochastic-rs-core/3.0.0-rc.7/)
![License](https://img.shields.io/crates/l/stochastic-rs-core?style=flat-square)

# stochastic-rs-core

`SimdRng` generates uniform draws for the CPU samplers in `stochastic-rs`.
It uses xoshiro256++ for 64-bit draws and xoshiro128++ for 32-bit draws,
and implements `rand::Rng`. Use `next_f64()` for a single value or
`fill_uniform_f64(&mut out)` for a slice. Both sample from `[0, 1)`.

## Replaying a stream

```rust
use stochastic_rs_core::simd_rng::{Deterministic, SeedExt};

let seed = Deterministic::new(42);
let mut rng = seed.rng();
let mut draws = [0.0; 8];
rng.fill_uniform_f64(&mut draws);

seed.reseed(42);
let mut replay = [0.0; 8];
seed.rng().fill_uniform_f64(&mut replay);
assert_eq!(draws, replay);
```

Each `seed.rng()` advances the source. Reseeding affects future generators,
while existing generators keep their own state. Cloning `Deterministic`
copies its current position. Use `Unseeded` for automatic seeding.

A process takes its seed source by value. A distribution stores the law's
parameters separately and binds them to a stream with `law.seeded(&seed)`.
See [seeding and RNGs](https://stochastic.rust-dd.com/docs/concepts/seeding).

The experimental `unstable-dual-stream-rng` feature exposes `SimdRngDual`.
It interleaves two engines per precision. Select it explicitly and benchmark
your fill sizes before switching, as it changes the seeded sequence.

## Installation

The [`stochastic-rs` umbrella crate](https://github.com/rust-dd/stochastic-rs)
re-exports this crate. For the example above, depend on the core crate directly.

```toml
[dependencies]
stochastic-rs-core = "=3.0.0-rc.7"
```

- [API reference](https://docs.rs/stochastic-rs-core/3.0.0-rc.7/)
- [API stability and reproducibility](https://stochastic.rust-dd.com/docs/stability)
- [Tutorials](https://stochastic.rust-dd.com/docs/tutorials)

## License

MIT
