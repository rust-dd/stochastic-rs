use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use criterion::measurement::WallTime;
use ndarray::array;
use stochastic_rs::quant::calibration::BlackKarasinskiParams;
use stochastic_rs::quant::calibration::BlackKarasinskiSwaptionCalibrator;
use stochastic_rs::quant::calibration::CalibrationOptions;
use stochastic_rs::quant::calibration::G2ppParams;
use stochastic_rs::quant::calibration::G2ppSwaptionCalibrator;
use stochastic_rs::quant::calibration::HullWhiteParams;
use stochastic_rs::quant::calibration::HullWhiteSwaptionCalibrator;
use stochastic_rs::quant::calibration::SabrCapletCalibrator;
use stochastic_rs::quant::calibration::SabrCapletParams;
use stochastic_rs::quant::calibration::SwaptionQuote;
use stochastic_rs::quant::curves::DiscountCurve;
use stochastic_rs::quant::curves::InterpolationMethod;
use stochastic_rs::quant::instruments::option::SwaptionDirection;
use stochastic_rs::quant::pricing::SabrParams;
use stochastic_rs::quant::pricing::sabr::hagan_implied_vol;
use stochastic_rs::traits::CalibrationResult;
use stochastic_rs::traits::Calibrator;

#[path = "../tests/it/lm_calibration/fixtures.rs"]
mod fixtures;

fn calibration(c: &mut Criterion) {
  let mut group = c.benchmark_group("calibration");
  group
    .sample_size(20)
    .measurement_time(Duration::from_secs(5));
  for case in fixtures::cases() {
    group.bench_function(case.name, |b| {
      let (converged, rmse) = (case.run)();
      assert!(
        converged != Some(false) && rmse < case.max_rmse,
        "{}: converged={converged:?}, RMSE={rmse}",
        case.name
      );
      b.iter(|| black_box((case.run)()))
    });
  }
  group.finish();
}

fn fit(group: &mut BenchmarkGroup<'_, WallTime>, name: &str, model: impl Calibrator) {
  group.bench_function(name, |b| {
    let run = || model.calibrate(None).unwrap();
    let result = run();
    assert!(
      result.converged() && result.rmse() < 1e-4,
      "{name}: {:?}, RMSE={}",
      result.message(),
      result.rmse()
    );
    b.iter(run)
  });
}

fn nelder_mead(c: &mut Criterion) {
  let mut group = c.benchmark_group("calibration/nelder_mead");
  group
    .sample_size(10)
    .measurement_time(Duration::from_secs(5));
  let curve = DiscountCurve::from_zero_rates(
    array![0.5, 1.0, 5.0, 10.0].view(),
    array![0.03, 0.03, 0.03, 0.03].view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let quotes = [(1.0, 2.0, 0.22), (2.0, 2.0, 0.20)].map(|(tau, tenor, vol)| {
    SwaptionQuote::new(tau, tenor, vol, 0.5, SwaptionDirection::Payer, None)
  });
  let hw = HullWhiteParams::new(0.1, 0.01, 0.03, 0.002);
  fit(
    &mut group,
    "hull_white",
    HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, hw),
  );
  let bk = BlackKarasinskiParams::new(0.1, 0.2, 0.03, 0.03);
  fit(
    &mut group,
    "black_karasinski",
    BlackKarasinskiSwaptionCalibrator::new(&quotes, &curve, 1.0, 8, bk),
  );
  let g2 = G2ppParams::new(0.4, 0.08, 0.012, 0.0072, -0.9, 0.03);
  fit(
    &mut group,
    "g2pp",
    G2ppSwaptionCalibrator::new(&quotes, &curve, 1.0, g2),
  );

  let truth = SabrParams::new(0.035, 0.5, -0.25, 0.45);
  let strikes: Vec<_> = (0..=10).map(|i| 0.02 + 0.004 * f64::from(i)).collect();
  let vols = strikes
    .iter()
    .map(|&k| hagan_implied_vol(k, 0.04, 2.0, &truth))
    .collect();
  let start = SabrCapletParams::new(SabrParams::new(0.03, 0.5, -0.1, 0.3), 0.0);
  fit(
    &mut group,
    "sabr_caplet",
    SabrCapletCalibrator::new(0.04, 2.0, strikes, vols, start).with_options(
      CalibrationOptions::default()
        .with_max_iterations(800)
        .with_tolerance(1e-12),
    ),
  );
  group.finish();
}

criterion_group!(benches, calibration, nelder_mead);
criterion_main!(benches);
