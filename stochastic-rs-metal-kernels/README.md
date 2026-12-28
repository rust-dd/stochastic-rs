# Metal kernels

This unpublished crate provides the Apple Silicon kernels for fractional
Gaussian noise, fractional Brownian sheets and the Euler engine.
`stochastic-rs-stochastic` embeds the compiled library. Downstream users can
build with stable Rust without installing a Metal compiler.

## Regenerate the library

On Apple Silicon, install `cargo-metal` matching the `metal-oxide` version in
the workspace `Cargo.toml`. From the workspace root, run

```sh
cargo metal setup
unset METAL_OXIDE_ARTIFACTS
cargo build --locked -p stochastic-rs-stochastic --features metal
```

The host crate's build script derives the files in `src/euler/entries/` from
its Euler family definitions. Each combination of jump and gamma inputs
that changes the draws a family consumes gets its own entry. The
`metal_oxide::kernels` macro compiles changed inputs using fast math and
writes the library and metadata to `stochastic-rs-stochastic/metal/`.

## Check the artifacts

CI sets `METAL_OXIDE_ARTIFACTS=locked` to reject stale entries or a stale
library. Test in this mode on hardware before committing the kernel sources,
generated entries and packaged library together.

```sh
METAL_OXIDE_ARTIFACTS=locked \
  cargo test --locked -p stochastic-rs-stochastic --features metal -- --test-threads=1
```

The bitwise comparisons are ignored by default. See the separate instructions
for [Euler paths](../stochastic-rs-stochastic/tests/fixtures/metal_euler.md)
and [Volterra expressions](../stochastic-rs-stochastic/tests/fixtures/metal_euler_program.md).

## Deployment target

The bundled library targets macOS 15 on Apple Silicon. Hardware tests run on
macOS 27. To check the actual deployment target after linking, inspect the
AIR in the packaged library from the workspace root.

```sh
xcrun metal-objdump --metallib --disassemble \
  stochastic-rs-stochastic/metal/src/device/metal.rs/bindings-fast/kernels.metallib \
  | grep '^target triple' | sort | uniq -c
```

The host's `probe()` opens the device and creates a pipeline from the library.
Run a kernel on the oldest target system before claiming support for it.
