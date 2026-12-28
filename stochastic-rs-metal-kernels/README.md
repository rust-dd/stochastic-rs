# Metal kernels

Rust device code for the Apple Silicon Metal backend of `stochastic-rs-stochastic`,
which launches it through
`#[metal_oxide::kernels(path = "../stochastic-rs-metal-kernels", math = "fast")]`.
The host crate embeds the compiled library, so downstream builds use stable Rust
and need no Metal compiler. The kernel crate is not published.

To regenerate the packaged library, install the `cargo-metal` version pinned
for `metal-oxide` in the workspace, run `cargo metal setup`, then build
`cargo build --locked -p stochastic-rs-stochastic --features metal` with
`METAL_OXIDE_ARTIFACTS` unset. The build script derives Euler entry names
from the family definitions. The kernel macro compiles changed inputs and
saves the library and metadata in `stochastic-rs-stochastic/metal/`.

CI sets `METAL_OXIDE_ARTIFACTS=locked` to reject stale entries or a stale
library. Check this mode after regenerating the library and before committing.

Commit kernel sources, Euler entries and `stochastic-rs-stochastic/metal/` together.
The kernels build with fast math, and the artifact records the numerical mode.
The runtime validates the library digest, ABI and device requirements when loading.
Run the stochastic crate's Metal tests on hardware after regeneration.

The fGN, sheet and Euler pipelines use these Rust kernels. Euler family formulas
are shared with the host and CUDA generator. The build script derives the entry
names; a family gets one entry per jump/gamma shape that changes the draws it reads.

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
