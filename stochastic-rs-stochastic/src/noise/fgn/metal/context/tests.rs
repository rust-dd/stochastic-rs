use std::time::Instant;

use ndarray::Array1;
use ndrustfft::FftHandler;
use ndrustfft::ndfft_inplace;
use num_complex::Complex64;
use stochastic_rs_core::simd_rng::Unseeded;

use super::super::Fgn;
use super::*;
use crate::device::Backend;
use crate::device::Metal;
use crate::device::noise::philox::LN_2_23;
use crate::device::noise::philox::SITE_FGN;
use crate::device::noise::philox::philox4x32_10;
use crate::device::noise::philox::u01_f32;
use crate::device::noise::philox::u01_f32_zero_cell;

fn reference(launch: Launch<'_>) -> Vec<f64> {
  let len = 2 * launch.n;
  let size = launch.n - launch.offset;
  let start = (launch.first_cell / len as u64) as usize;
  let handler = FftHandler::new(len);
  let scale = (size as f64).powf(-launch.hurst) * launch.t.powf(launch.hurst);
  let mut out = Vec::new();
  for pair in start / 2..(start + launch.m).div_ceil(2) {
    let mut frequency = Array1::from_shape_fn(len, |j| {
      let cell = (pair * 2 * len + j) as u64;
      let normal = |which| {
        let [a, b, c, _] = philox4x32_10(
          [cell as u32, (cell >> 32) as u32, which, SITE_FGN],
          launch.key,
        );
        let e = if a >> 9 == 0 {
          LN_2_23 - u01_f32_zero_cell(a, b).ln()
        } else {
          -u01_f32(a).ln()
        };
        f64::from((2.0 * e).sqrt() * (std::f32::consts::TAU * u01_f32(c)).cos())
      };
      Complex64::new(normal(0), normal(1)) * f64::from(launch.sqrt_eigs[j])
    });
    ndfft_inplace(&mut frequency, &handler, 0);
    for row in 2 * pair..2 * pair + 2 {
      if (start..start + launch.m).contains(&row) {
        out.extend(
          frequency
            .iter()
            .skip(1)
            .take(size)
            .map(|v| scale * if row % 2 == 0 { v.re } else { v.im }),
        );
      }
    }
  }
  out
}

#[test]
fn paired_fft_matches_cpu_across_tile_and_row_boundaries() {
  let info = Metal::default().probe().expect("Metal device");
  assert_eq!(info.backend, "Metal");
  assert_eq!(info.precisions, &["f32"]);
  let mut ctx = Context::new(0).expect("Metal FFT pipelines");
  let max = ctx.max_threads;
  println!(
    "Metal device={} f32 fallback=false shared memory",
    info.name
  );
  for size in [1, 31, 32, 33, 1023, 1024, 1025, 8193, 32769] {
    let fgn = Fgn::<f32>::new(0.65, size, Some(1.0), Unseeded);
    let n = fgn.padded_n;
    for first in [0, 1] {
      let launch = Launch {
        sqrt_eigs: fgn.sqrt_eigenvalues(),
        n,
        m: 3,
        offset: fgn.offset,
        hurst: fgn.hurst() as f64,
        t: 1.0,
        key: [9, 17],
        first_cell: first * (2 * n) as u64,
        ordinal: 0,
      };
      let mut output = ctx
        .common
        .device
        .buffer_zeroed(launch.out_len().unwrap())
        .unwrap();
      let expected = reference(launch);
      let mut caps = vec![32, 128, 256, 512, max];
      caps.retain(|&c| c <= max);
      caps.sort_unstable();
      caps.dedup_by_key(|c| (*c).min(n));
      for cap in caps {
        ctx.sized.clear();
        ctx.max_threads = cap;
        let (log_tile, passes) = plan((2 * n).trailing_zeros() as usize, cap);
        ctx.run(launch, &mut output).unwrap();
        let t = Instant::now();
        for _ in 0..4 {
          ctx.run(launch, &mut output).unwrap();
        }
        let run = t.elapsed() / 4;
        let t = Instant::now();
        let values = output.read().wait().to_vec();
        let read = t.elapsed();
        assert_eq!(values.len(), expected.len());
        let mut worst = 0.0_f64;
        for (&v, &e) in values.iter().zip(&expected) {
          let error = (f64::from(v) - e).abs();
          assert!(
            error < 2e-5 * (1.0 + e.abs()),
            "n={n} first={first} cap={cap} {v} vs {e}"
          );
          worst = worst.max(error);
        }
        println!(
          "size={size} first={first} tile={} threads={} passes={passes:?} max_error={worst:.3e} kernel_sync={run:?} host_copy={read:?}",
          1 << log_tile,
          1 << (log_tile - 1)
        );
      }
    }
  }
}
