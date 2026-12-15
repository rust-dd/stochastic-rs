use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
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
use stochastic_rs::quant::calibration::rbergomi::RBergomiParams;
use stochastic_rs::quant::calibration::rbergomi::RBergomiXi0;
use stochastic_rs::quant::calibration::rbergomi::simulate_rbergomi_terminal_samples;
use stochastic_rs::quant::curves::DiscountCurve;
use stochastic_rs::quant::curves::InterpolationMethod;
use stochastic_rs::quant::instruments::option::SwaptionDirection;
use stochastic_rs::quant::pricing::SabrParams;
use stochastic_rs::quant::pricing::rbergomi::RBergomiPricer;
use stochastic_rs::quant::pricing::sabr::hagan_implied_vol;
use stochastic_rs::simd_rng::Deterministic;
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

fn rbergomi(c: &mut Criterion) {
  let mut group = c.benchmark_group("calibration/rbergomi");
  group.warm_up_time(Duration::from_millis(500));
  group.measurement_time(Duration::from_secs(3));
  group.sample_size(10);
  for (curve, xi0) in [
    ("flat", RBergomiXi0::Constant(0.04)),
    (
      "piecewise",
      RBergomiXi0::PiecewiseConstant {
        maturities: (0..=24).map(|i| i as f64 / 24.0).collect(),
        values: (0..24).map(|i| 0.03 + 0.001 * i as f64).collect(),
      },
    ),
    (
      "nelson_siegel",
      RBergomiXi0::NelsonSiegel {
        beta0: 0.04,
        beta1: -0.01,
        beta2: 0.02,
        tau: 0.35,
      },
    ),
  ] {
    let params = RBergomiParams::new(0.12, -0.72, 1.6, xi0);
    for (paths, steps) in [(128, 16), (2048, 96)] {
      let size = format!("{paths}x{steps}");
      group.throughput(Throughput::Elements(paths as u64));
      group.bench_function(BenchmarkId::new(format!("{curve}/terminal"), &size), |b| {
        b.iter(|| {
          simulate_rbergomi_terminal_samples(
            black_box(&params),
            100.0,
            0.02,
            0.01,
            1.0,
            paths,
            steps,
            12,
            &Deterministic::new(37),
          )
        })
      });
      let pricer = RBergomiPricer::new(params.clone())
        .with_paths(paths)
        .with_steps_per_year(steps)
        .with_seed(Deterministic::new(37));
      group.bench_function(BenchmarkId::new(format!("{curve}/pairs"), &size), |b| {
        b.iter(|| black_box(&pricer).price_call_estimate(100.0, 100.0, 0.02, 0.01, 1.0))
      });
    }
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

criterion_group!(benches, calibration, nelder_mead, rbergomi);
criterion_main!(benches);
