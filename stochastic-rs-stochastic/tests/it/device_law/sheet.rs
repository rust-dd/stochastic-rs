//! The sheet, a two-dimensional field from the device's own circulant-embedding pipeline: its
//! spread at grid points and of their differences, read as interquartile ranges, against the host.

use ndarray::Array2;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::device::SheetBackend;
use stochastic_rs_stochastic::sheet::fbs::Fbs;
use stochastic_rs_stochastic::traits::FloatExt;
use stochastic_rs_stochastic::traits::ProcessExt;

use super::common::Device;
use super::common::M;
use super::common::agrees;

/// Sheets per comparison: enough that an interquartile range is stable to
/// the tolerance below.
const SHEETS: usize = 6 * M;

/// The mean of one grid point across the sheets.
fn point_mean(sheets: &[Array2<f32>], i: usize, j: usize) -> f64 {
  sheets.iter().map(|s| s[(i, j)] as f64).sum::<f64>() / sheets.len() as f64
}

/// The interquartile range of `values`.
fn iqr(mut values: Vec<f64>) -> f64 {
  values.sort_by(|a, b| a.partial_cmp(b).unwrap());
  values[3 * values.len() / 4] - values[values.len() / 4]
}

/// The interquartile range of one grid point across the sheets.
fn point_spread(sheets: &[Array2<f32>], i: usize, j: usize) -> f64 {
  iqr(sheets.iter().map(|s| s[(i, j)] as f64).collect())
}

/// The interquartile range of the difference between two grid points.
fn increment_spread(sheets: &[Array2<f32>], p: (usize, usize), q: (usize, usize)) -> f64 {
  iqr(sheets.iter().map(|s| (s[p] - s[q]) as f64).collect())
}

/// The device pipeline carries the host field's law: every sheet has the grid's shape and
/// finite values, and the grid points' centres, spreads and difference spreads agree.
#[test]
fn the_sheet_pipeline_matches_the_cpu_field() {
  let build = || Fbs::<f32, _>::new(0.7, 17, 9, 1.0, Deterministic::new(19));
  let device = build().on::<Device>().sample_par(SHEETS);
  let host = build().sample_par(SHEETS);
  assert_eq!(device.len(), SHEETS);
  assert!(
    device
      .iter()
      .all(|s| s.dim() == (17, 9) && s.iter().all(|v| v.is_finite())),
    "a device sheet has the wrong shape or left the reals"
  );
  for (i, j) in [(16, 8), (8, 4), (0, 8), (16, 0)] {
    let (h, d) = (point_mean(&host, i, j), point_mean(&device, i, j));
    let scale = point_spread(&host, i, j) / (SHEETS as f64).sqrt();
    assert!(
      (h - d).abs() < 5.0 * scale,
      "Fbs ({i},{j}) mean: host {h}, device {d}"
    );
    agrees(
      point_spread(&host, i, j),
      point_spread(&device, i, j),
      0.06,
      &format!("Fbs ({i},{j}) spread"),
    );
  }
  for (p, q) in [((16, 8), (8, 4)), ((0, 8), (16, 8)), ((16, 0), (16, 8))] {
    agrees(
      increment_spread(&host, p, q),
      increment_spread(&device, p, q),
      0.06,
      &format!("Fbs increment {p:?} − {q:?} spread"),
    );
  }
}

/// A sheet's normals count the batch-global sheet, so a batch of seven is the first seven sheets
/// of a batch of eight.
#[test]
fn a_device_sheet_does_not_depend_on_its_batch_size() {
  let build = || Fbs::<f32, _>::new(0.7, 17, 9, 1.0, Deterministic::new(29)).on::<Device>();
  let (seven, eight) = (build().sample_par(7), build().sample_par(8));
  assert_eq!(seven[..], eight[..7], "a sheet moved with its batch's size");
}

/// A grid whose embedding sides are not powers of two has no radix-2 transform; the device
/// build samples on the host and is the host build to the bit.
#[test]
fn a_grid_off_the_powers_of_two_keeps_the_sheet_on_the_host() {
  let build = || Fbs::<f32, _>::new(0.7, 12, 9, 1.0, Deterministic::new(23));
  assert_eq!(build().on::<Device>().sample_par(4), build().sample_par(4));
  assert_eq!(build().on::<Device>().sample(), build().sample());
}

/// Padding extends the FFT, while the output increments still have variance 2‖Δ‖^(2H).
fn check_padded_sheet<T: FloatExt>()
where
  Device: SheetBackend<T>,
{
  let real = T::from_f64_fast;
  let build = |seed| Fbs::new(real(0.7), 9, 17, real(0.5), Deterministic::new(seed)).on::<Device>();
  let process = build(307);
  assert!(process.device_ready());
  let whole = process.backend().try_sheets(&process, 7).unwrap();
  let chunked = build(307)
    .with_backend(Device::default().with_batch_budget(1))
    .try_sample_par(7)
    .unwrap();
  assert_eq!(whole, chunked);
  assert_ne!(whole[0], whole[1]);

  let (dy, dx) = (0.5_f64 / 9.0, 0.5_f64 / 17.0);
  let points = [
    ((1, 0), dy),
    ((0, 1), dx),
    ((8, 16), (8.0 * dy).hypot(16.0 * dx)),
  ];
  let seeds = [311, 313, 317];
  let mut sums = [0.0; 3];
  for seed in seeds {
    let sheets = build(seed)
      .with_backend(Device::default().with_batch_budget(16 << 20))
      .try_sample_par(M)
      .unwrap();
    assert_eq!(sheets.len(), M);
    assert!(
      sheets
        .iter()
        .all(|s| s.dim() == (9, 17) && s.iter().all(|v| v.is_finite()))
    );
    for (sum, (point, _)) in sums.iter_mut().zip(points) {
      *sum += sheets
        .iter()
        .map(|s| (s[point] - s[(0, 0)]).to_f64().unwrap().powi(2))
        .sum::<f64>();
    }
  }
  let count = (M * seeds.len()) as f64;
  for (sum, (point, distance)) in sums.into_iter().zip(points) {
    let target = 2.0 * distance.powf(1.4);
    let observed = sum / count;
    assert!(
      (observed / target - 1.0).abs() < 6.0 * (2.0 / count).sqrt(),
      "increment to {point:?}: variance {observed}, expected {target}"
    );
  }
}

#[test]
fn padded_f32_sheets_keep_their_grid_and_stream() {
  check_padded_sheet::<f32>();
}

#[cfg(feature = "cuda")]
#[test]
fn padded_f64_sheets_keep_their_grid_and_stream() {
  check_padded_sheet::<f64>();
}
