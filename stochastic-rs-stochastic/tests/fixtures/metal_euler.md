The `euler::family_parity::migration` tests reuse all existing family probes.
They cover every family under all four jump/gamma shape combinations, three raw
u64 seeds, all 64 grid points in every returned plane, three paths starting at
global path 3, both first-point conventions, and near-u32 path offsets for GBM
and the four-noise correlated GBM family. Every shape is checked for exact
repeatability and split-launch identity before recording. The live-series
family also pins 1 and 511 terms. A separate test checks 512 terms against an
independent reference.

The fixture starts with `STOEULR1` and a little-endian family count. Each
case stores a u32 label length, UTF-8 label, u32 value count and f32 bits in
plane/path/step order. The test compares every bit, including signed zeros
and non-finite results from diagnostic shape combinations.

The fixture contains 1,761 cases and 2,497,635 bytes from the Euler kernels in
`MathMode::Fast` (relaxed math, fast fp32 functions, fast contraction). Its
`.meta` sibling records revision, metal-oxide version, the artifact's
`kernels.metallib` hash, GPU, operating system, Xcode/SDK and math mode.
The checked-in recording used metal-oxide 0.1.0-alpha.1 and was replayed
on classic Metal. Its hash identifies the library used at capture time.
Fast math can change the last bits across GPU models and compiler versions. To isolate a kernel
change, record both revisions on the same device with the same toolchain.
On the Apple Paravirtual device, adding Lifted Heston preserved all 1,748
existing cases bit for bit. The 13 new cases cover its two output planes.
Record a new fixture only after the family law and edge tests pass.

Stop other GPU work and fill in the provenance fields below. Run the recorder
from the workspace root, writing to a new directory so both files can be
created exclusively.

```sh
capture_dir=$(mktemp -d)
STOCHASTIC_RS_EULER_FIXTURE="$capture_dir/metal_euler.bin" \
STOCHASTIC_RS_EULER_BASELINE_LABEL='revision=<sha>; metal-oxide=<version>; artifact=<metallib sha256>; GPU=<name>; OS=<version>; Xcode=<version>; SDK=<version>; math=Fast; Euler=metal-oxide' \
cargo test -p stochastic-rs-stochastic --features metal --lib --locked \
  euler::family_parity::migration::record_euler_paths -- --ignored --exact --test-threads=1
```

The recorder creates `metal_euler.bin` and `metal_euler.meta` in `$capture_dir`.
Review both before replacing the checked-in pair. Without
`STOCHASTIC_RS_EULER_FIXTURE` the recorder targets the existing files in this
directory and fails if they are present. The following comparison reads
the checked-in fixture without updating it.

```sh
METAL_OXIDE_BACKEND=classic \
cargo test -p stochastic-rs-stochastic --features metal --lib --locked \
  euler::family_parity::migration::euler_paths_match_recording -- --ignored --exact --test-threads=1
```

On a Metal 4 GPU, repeat with `METAL_OXIDE_BACKEND=metal4`. These cases exercise
the Euler frame with Philox-4x32-10 noise. Fractional increment handoff, actual process seed
advancement, all twelve jump laws, and the 512-term live-series correction need
their dedicated tests.
