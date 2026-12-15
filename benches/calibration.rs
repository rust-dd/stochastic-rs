use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use stochastic_rs::quant::calibration::rbergomi::RBergomiParams;
use stochastic_rs::quant::calibration::rbergomi::RBergomiXi0;
use stochastic_rs::quant::calibration::rbergomi::simulate_rbergomi_terminal_samples;
use stochastic_rs::quant::pricing::rbergomi::RBergomiPricer;
use stochastic_rs::simd_rng::Deterministic;

#[path = "../tests/common/lm_calibration.rs"]
mod fixtures;

fn calibration(c: &mut Criterion) {
  let mut group = c.benchmark_group("calibration");
  group
    .sample_size(20)
    .measurement_time(Duration::from_secs(5));
  for case in fixtures::cases() {
    let (converged, rmse) = (case.run)();
    assert!(
      converged != Some(false) && rmse < case.max_rmse,
      "{}: converged={converged:?}, RMSE={rmse}",
      case.name
    );
    group.bench_function(case.name, |b| b.iter(|| black_box((case.run)())));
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
    let params = RBergomiParams {
      hurst: 0.12,
      rho: -0.72,
      eta: 1.6,
      xi0,
    };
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

criterion_group!(benches, calibration, rbergomi);
criterion_main!(benches);
