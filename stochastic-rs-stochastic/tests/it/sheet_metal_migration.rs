//! Recorded sheet bits, chunked streams, and owned output at the sampling boundary.

#![cfg(metal_backend)]

use std::sync::{Arc, Barrier};

use stochastic_rs_core::simd_rng::{Deterministic, SeedExt};
use stochastic_rs_stochastic::{
  device::{Backend, DeviceError, Metal},
  sheet::fbs::Fbs,
  traits::ProcessExt,
};

const GRIDS: [(usize, usize); 14] = [
  (2, 2),
  (3, 5),
  (5, 3),
  (9, 17),
  (17, 9),
  (33, 65),
  (129, 17),
  (17, 129),
  (257, 65),
  (3, 1025),
  (1025, 3),
  (5, 2049),
  (2049, 5),
  (3, 4097),
];

fn process(m: usize, n: usize, h: f32, r: f32, seed: u64) -> Fbs<f32, Deterministic, Metal> {
  Fbs::new(h, m, n, r, Deterministic::new(seed)).on::<Metal>()
}

#[test]
fn seeded_sheets_match_the_recording() {
  let virtual_gpu = Metal::default().probe().unwrap().name == "Apple Paravirtual device";
  let mut pins = include_str!("../fixtures/metal_sheet.txt").lines();
  for (m, n) in GRIDS {
    for (h, r) in [(0.3, 1.0), (0.7, 1.0), (0.9, 2.0)] {
      let sheets = process(m, n, h, r, 37).sample_par(3);
      let chunked = process(m, n, h, r, 37)
        .with_backend(Metal::default().with_batch_budget(1))
        .sample_par(3);
      assert_eq!(sheets, chunked, "{m}x{n}, h={h}, r={r}");
      for (sheet, values) in sheets.iter().enumerate() {
        for i in [0, m / 2, m - 1] {
          for j in [0, n / 2, n - 1] {
            let fields = pins.next().unwrap().split_whitespace().collect::<Vec<_>>();
            assert_eq!(fields[0].parse::<usize>().unwrap(), m);
            assert_eq!(fields[1].parse::<usize>().unwrap(), n);
            assert_eq!(fields[2].parse::<f32>().unwrap(), h);
            assert_eq!(fields[3].parse::<f32>().unwrap(), r);
            assert_eq!(fields[4].parse::<usize>().unwrap(), sheet);
            assert_eq!(fields[5].parse::<usize>().unwrap(), i);
            assert_eq!(fields[6].parse::<usize>().unwrap(), j);
            // The final columns hold native and paravirtual Metal bits. A dash marks
            // a changed value for which only a paravirtual recording exists.
            assert_eq!(fields.len(), 9);
            let got = values[(i, j)];
            let recorded = if virtual_gpu { fields[8] } else { fields[7] };
            if !virtual_gpu && recorded == "-" {
              let want = f32::from_bits(fields[8].parse().unwrap());
              // The two GPUs differed by up to 24 f32 epsilons in the control run.
              let tolerance = 64.0 * f32::EPSILON * want.abs().max(1.0);
              assert!(
                (got - want).abs() <= tolerance,
                "{m}x{n}, h={h}, r={r}, sheet={sheet}, ({i},{j}): {got} vs {want}"
              );
            } else {
              assert_eq!(
                got.to_bits(),
                recorded.parse::<u32>().unwrap(),
                "{m}x{n}, h={h}, r={r}, sheet={sheet}, ({i},{j})"
              );
            }
          }
        }
      }
    }
  }
  assert!(pins.next().is_none());
}

#[test]
fn rectangular_sheets_keep_their_stream_across_chunk_boundaries() {
  for (m, n) in [
    (2, 2),
    (3, 17),
    (17, 3),
    (9, 17),
    (65, 33),
    (3, 2049),
    (2049, 3),
  ] {
    let make = || process(m, n, 0.7, 1.0, 41);
    let whole = make().try_sample_par(7).unwrap();
    // These H = 0.7, r = 1 grids need one extra period step before
    // rounding to a power of two, except the already valid 2 × 2 field.
    let cells = if (m, n) == (2, 2) {
      4
    } else {
      16 * (m - 1) * (n - 1)
    };
    let bytes = (4 * cells + m * n) * 4;
    for chunk in [1, 2, 3, 5] {
      let chunked = make()
        .with_backend(Metal::default().with_batch_budget(bytes * chunk))
        .try_sample_par(7)
        .unwrap();
      assert_eq!(chunked, whole, "{m}x{n}, chunk={chunk}");
    }
    assert_ne!(whole[0], whole[1]);
  }
}

#[test]
fn public_sampling_forms_and_empty_batches_advance_one_seed() {
  let make = || process(17, 9, 0.7, 1.0, 43);
  assert_eq!(make().sample(), make().sample_par(1)[0]);
  assert_eq!(make().try_sample().unwrap(), make().sample());
  assert_eq!(make().try_sample_par(5).unwrap(), make().sample_par(5));
  assert_eq!(make().sample_map(5, Clone::clone), make().sample_par(5));
  let fbs = make();
  let expected = fbs.seed().clone();
  for sheets in [0, 1, 0, 5] {
    assert_eq!(fbs.try_sample_par(sheets).unwrap().len(), sheets);
    expected.next_seed();
    assert_eq!(fbs.seed().current(), expected.current());
  }
  let invalid = make().with_backend(Metal::new(usize::MAX));
  let expected = invalid.seed().clone();
  assert!(matches!(
    invalid.try_sample(),
    Err(DeviceError::Unavailable(_))
  ));
  expected.next_seed();
  assert_eq!(invalid.seed().current(), expected.current());
  assert!(invalid.try_sample_par(0).unwrap().is_empty());
}

#[test]
fn replacing_the_embedding_preserves_the_metal_handle_and_stream() {
  let device = Metal::default().with_batch_budget(1 << 20);
  let rebuilt = process(9, 5, 0.3, 1.0, 71)
    .with_backend(device.clone())
    .with_rows(17)
    .with_cols(9)
    .with_r(2.0)
    .with_hurst(0.9);
  assert_eq!(rebuilt.backend(), &device);
  assert_eq!(rebuilt.seed().current(), 71);
  let fresh = process(17, 9, 0.9, 2.0, 71).with_backend(device);
  assert_eq!(rebuilt.sample_par(3), fresh.sample_par(3));
}

#[test]
fn returned_sheets_survive_concurrent_cache_reuse() {
  let barrier = Arc::new(Barrier::new(3));
  let workers = (0..3)
    .map(|worker| {
      let barrier = barrier.clone();
      std::thread::spawn(move || {
        let make = || process(17, 9, 0.7, 1.0, 47 + worker);
        let expected = make().try_sample_par(3);
        barrier.wait();
        let expected = expected.unwrap();
        for round in 0..5 {
          let actual = make().sample_map(3, |sheet| {
            let before = sheet.clone();
            let other = process(9, 17, 0.3, 1.0, 53 + round).sample();
            assert!(other.iter().all(|value| value.is_finite()));
            assert_eq!(sheet, &before);
            before
          });
          assert_eq!(actual, expected);
        }
      })
    })
    .collect::<Vec<_>>();
  for worker in workers {
    worker.join().unwrap();
  }
}

fn standardized_error(values: impl Iterator<Item = f64>, expected: f64) -> f64 {
  let (mut count, mut mean, mut squared) = (0.0, 0.0, 0.0);
  for value in values {
    assert!(value.is_finite());
    count += 1.0;
    let delta = value - mean;
    mean += delta / count;
    squared += delta * (value - mean);
  }
  let error = (mean - expected).abs() / (squared / (count - 1.0) / count).sqrt();
  assert!(error.is_finite());
  error
}

/// The increment covariance is |s|^(2H) + |t|^(2H) - |s-t|^(2H).
/// Kroese & Botev (2015), Spatial process simulation, §4.4, arXiv:1308.0399.
#[test]
fn rectangular_field_increments_have_the_isotropic_covariance() {
  for h in [0.3_f32, 0.7] {
    let exponent = 2.0 * f64::from(h);
    let y = 4.0 / 17.0_f64;
    let x = 16.0 / 33.0_f64;
    let expected = [
      2.0 * y.powf(exponent),
      2.0 * x.powf(exponent),
      y.powf(exponent) + x.powf(exponent) - y.hypot(x).powf(exponent),
    ];
    let best = [311, 313, 317]
      .into_iter()
      .map(|seed| {
        let sheets = process(17, 33, h, 1.0, seed).sample_par(4096);
        let increments = ndarray::Array2::from_shape_fn((sheets.len(), 2), |(i, axis)| {
          let point = if axis == 0 { (4, 0) } else { (0, 16) };
          f64::from(sheets[i][point] - sheets[i][(0, 0)])
        });
        let mut worst = 0.0_f64;
        for (statistic, want) in expected.into_iter().enumerate() {
          let values = increments.outer_iter().map(|v| match statistic {
            0 => v[0] * v[0],
            1 => v[1] * v[1],
            _ => v[0] * v[1],
          });
          worst = worst.max(standardized_error(values, want));
        }
        let independent =
          (0..sheets.len() / 2).map(|i| increments[(2 * i, 0)] * increments[(2 * i + 1, 0)]);
        worst.max(standardized_error(independent, 0.0))
      })
      .fold(f64::INFINITY, f64::min);
    assert!(
      best < 5.0,
      "h={h}: covariance differs by {best} standard errors"
    );
  }
}
