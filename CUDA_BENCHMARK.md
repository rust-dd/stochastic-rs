# CUDA benchmarks

The desktop and Colab runs below used different hosts, workloads and timing
methods. Compare CPU and CUDA within each row. These measurements describe
earlier builds. They do not predict the speedup on another machine.

## Run the current benchmarks

Run these commands from the workspace root on a machine with an NVIDIA GPU,
the CUDA driver, NVRTC and cuFFT.

```bash
cargo bench --locked --bench fgn_cuda --features cuda
cargo run --locked --release --example cuda_engine_profile --features cuda
```

- [`fgn_cuda`](benches/fgn_cuda.rs) measures end-to-end fractional Gaussian
  noise (fGN) sampling with Criterion. It uses `f32`, H = 0.7 and the
  [shared fGN cases](benches/common/fgn.rs), plus three longer CUDA comparison
  cases. Set `STOCHASTIC_RS_CUDA_PROFILE=1` to log phase timings in a
  separate run.
- [`cuda_engine_profile`](examples/cuda_engine_profile.rs) reports kernel
  resource use and the best of five timings after warming up CUDA. It
  constructs the model inside each timed call. For geometric Brownian
  motion (GBM), `sample_map_view` reads the final value of each path on the
  host. For fGN, `sample_par` returns the complete batch.

## Desktop fGN sampling

The original `fgn_cuda_compare` suite used a 285K CPU, an RTX 4070 SUPER
and `mimalloc` as the global allocator. The library leaves that choice to
the application. The current `fgn_cuda` suite uses different batch sizes.

The tables show Criterion medians for `f32`. Here `n` counts values per
path and `m` counts paths. The timings include returning the data to the host.

### Single path (`sample`, m = 1)

| Backend | 1,024 | 4,096 | 16,384 | 65,536 |
|---|--:|--:|--:|--:|
| CPU (285K) | **7.9 µs** | **34.2 µs** | 150 µs | 601 µs |
| cuFFT (cudarc) | 51 µs | 83 µs | **102 µs** | **219 µs** |

### Batch (`sample_par`, n × m)

| Backend | 1,024 × 1,024 | 4,096 × 16,384 | 16,384 × 16,384 |
|---|--:|--:|--:|
| CPU (285K) | **556 µs** | **33.7 ms** | **143 ms** |
| cuFFT (cudarc) | 686 µs | 51.4 ms | 253 ms |

The GPU completed the two longest single paths faster. The CPU completed
all three batches faster, including the largest batch at 143 ms versus
253 ms. These cases locate a crossover between 4,096 and 16,384 points
for one path on this machine. They do not establish a general threshold.

### cuFFT batch pipeline breakdown

The sampler logged two phases. `compute` covers random number generation,
the FFT and extraction on the device. `dtoh` includes the transfer to the
host and the parallel copy from pinned staging memory.

| n × m | compute | dtoh | pipeline total |
|---|--:|--:|--:|
| 1,024 × 1,024 | 83 µs | 303 µs | 386 µs |
| 4,096 × 16,384 | 9.3 ms | 19.7 ms | 29 ms |
| 16,384 × 16,384 | 56 ms | **79 ms** | 135 ms |

The largest output holds 1 GiB of values. Its transfer and host copy took
79 ms, about 59% of the 135 ms pipeline time. The 253 ms end-to-end median
also includes work outside those phases, such as allocating and dropping
the result. The phase timings alone cannot attribute the entire difference.

In that run, copying directly into pageable host memory took about 280 ms.
Using a pinned staging buffer reduced the transfer itself to about 41 ms.
The implementation also parallelised the copy into owned memory and
touched the output pages while the GPU ran. Together these changes reduced
the end-to-end median for this batch from 481 ms to 253 ms.

## Euler engine: Colab Tesla T4

The [7 September 2026 profile](https://github.com/rust-dd/stochastic-rs/blob/32315f959c46fa1de571a49c6c68f9c156cb3507/examples/cuda_engine_profile.rs)
measured GBM with `sample_map_view` on a Tesla T4 and the Colab VM's CPU.
The callback read the last value of a borrowed row. The GPU still sent the
path data to the host. A terminal-only kernel would measure a different
workload.

### Kernel resources

The driver reported the following limits at 256 threads per block.

| dtype | registers/thread | local/thread | shared | blocks/SM | occupancy |
|---|--:|--:|--:|--:|--:|
| `float` | **31** | **0 B** | 0 B | 4 | **100 %** |
| `double` | 40 | 48 B | 0 B | 4 | **100 %** |

Four blocks of 256 threads fill the T4's 1,024 thread slots per streaming
multiprocessor. The driver reports theoretical occupancy. Average utilisation during the
call can be lower.

### GBM throughput

Each row reports the best of five calls. Throughput counts all grid points,
including the initial value, in billions per second. The figures use the
unrounded timings, so ratios of the displayed times can differ slightly.

| Paths | Points | Type | CPU (ms) | CUDA (ms) | CPU (Gpoints/s) | CUDA (Gpoints/s) | Speedup |
|---:|---:|---|--:|--:|--:|--:|--:|
| 10 000 | 1 024 | `f32` | 48.0 | **4.4** | 0.21 G | **2.35 G** | 11.01× |
| 50 000 | 1 024 | `f32` | 242.7 | **67.0** | 0.21 G | **0.76 G** | 3.62× |
| 10 000 | 4 096 | `f32` | 192.5 | **16.7** | 0.21 G | **2.45 G** | 11.49× |
| 10 000 | 1 024 | `f64` | 48.6 | **15.6** | 0.21 G | **0.66 G** | 3.12× |
| 50 000 | 1 024 | `f64` | 362.3 | **81.9** | 0.14 G | **0.63 G** | 4.43× |
| 10 000 | 4 096 | `f64` | 192.3 | **51.5** | 0.21 G | **0.80 G** | 3.74× |

The 50,000-path `f32` batch took 31.6 ms on CUDA in another run with the
same code, compared with 67.0 ms here. The timings do not identify the
source of that variation. The three `f64` cases ran 3.12–4.43 times as
fast on the GPU as on this host.

### fGN on the same machine

The FFT pipeline used `sample_par`, `f32` and H = 0.7, again taking the
best of five calls. The GPU completed all three batches faster than the
Colab CPU.

| Paths | Points | CPU (ms) | CUDA (ms) | Speedup |
|---:|---:|--:|--:|--:|
| 1 000 | 4 096 | 83.6 | 20.6 | **4.07×** |
| 1 000 | 16 384 | 360.4 | 117.7 | **3.06×** |
| 10 000 | 4 096 | 891.5 | 301.4 | **2.96×** |
