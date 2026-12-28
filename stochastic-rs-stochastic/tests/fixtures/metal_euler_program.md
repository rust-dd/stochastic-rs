The expression fixture records Volterra paths from the metal-oxide Euler
interpreter with fast math and Philox-4x32-10 noise. Each row gives the
case name, point index and hexadecimal f32 bits. The test compares every
bit, including NaN signs and payloads, infinities and signed zeros.

The 56 cases contain 113 values. The first line identifies the source
revision, compiler, library hash, GPU, operating system, Xcode, SDK and math
mode. This capture used metal-oxide 0.1.0-alpha.1 on an Apple M4 Max.
Classic Metal and Metal 4 produced identical bits in the recorded comparison.
Fast math can change results across devices and compiler versions.

The cases exercise all sixteen opcodes, stack depth eight, 62 instructions,
both long-program offsets, and a later step with nonzero time and state.
Both min/max operand orders cover NaNs and signed zeros. Zero cases take the
reciprocal inside the expression so the process's additions cannot hide a
wrong sign. Capture checks each case's intended result class, then writes its
raw bits without normalization. The first Volterra step has no accumulated
history.

Stop other GPU work, fill in the provenance fields and run the recorder
from the workspace root.

```sh
capture_dir=$(mktemp -d)
STOCHASTIC_RS_PROGRAM_FIXTURE="$capture_dir/metal_euler_program.txt" \
STOCHASTIC_RS_PROGRAM_BASELINE_LABEL='revision=<sha>; metal-oxide=<version>; artifact=<metallib sha256>; GPU=<name>; OS=<version>; Xcode=<version>; SDK=<version>; math=Fast; Euler=metal-oxide' \
cargo test -p stochastic-rs-stochastic --features metal --test it --locked \
  euler_program_metal::record_program_paths -- --ignored --exact --test-threads=1
```

The recorder creates a new file in `$capture_dir`. Review its provenance and
case coverage before copying it here. The comparison below always reads the
checked-in file and leaves it unchanged.

```sh
METAL_OXIDE_BACKEND=classic \
cargo test -p stochastic-rs-stochastic --features metal --test it --locked \
  euler_program_metal::program_paths_match_recording -- --ignored --exact --test-threads=1
```

Repeat with `METAL_OXIDE_BACKEND=metal4` to verify the other runtime backend.
