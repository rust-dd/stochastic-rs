use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use criterion::measurement::WallTime;
use ndarray::Array1;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::mc::antithetic;
use stochastic_rs::stochastic::mc::control_variates;
use stochastic_rs::stochastic::mc::importance_sampling;
use stochastic_rs::stochastic::mc::stratified;
use stochastic_rs::traits::FloatExt;

const PATHS: usize = 50_000;

/// One normal and a `max`: the cheapest payoff there is, so the cost of the
/// estimator's own accumulation shows.
fn payoff_1d(z: &Array1<f64>) -> f64 {
  z[0].max(0.0)
}

/// Call on the terminal value of a log-Euler geometric Brownian motion driven
/// by the 64 normals.
fn payoff_64_steps(z: &Array1<f64>) -> f64 {
  let dt = 1.0 / z.len() as f64;
  let drift = (0.05 - 0.5 * 0.2 * 0.2) * dt;
  let vol = 0.2 * dt.sqrt();
  let terminal = z.iter().fold(100.0, |s, &zj| s * (drift + vol * zj).exp());
  (terminal - 100.0).max(0.0)
}

fn bench_payoff<F>(group: &mut BenchmarkGroup<'_, WallTime>, name: &str, dim: usize, payoff: F)
where
  F: Fn(&Array1<f64>) -> f64 + Sync + Copy,
{
  group.bench_function(BenchmarkId::new("estimate", name), |b| {
    b.iter(|| black_box(antithetic::estimate(PATHS, dim, payoff, &Unseeded)));
  });
  group.bench_function(BenchmarkId::new("estimate_par", name), |b| {
    b.iter(|| black_box(antithetic::estimate_par(PATHS, dim, payoff, &Unseeded)));
  });
}

fn bench_antithetic(c: &mut Criterion) {
  let mut group = c.benchmark_group("mc_antithetic");
  group.throughput(Throughput::Elements(PATHS as u64));
  group
    .sample_size(20)
    .measurement_time(Duration::from_secs(4));
  bench_payoff(&mut group, "payoff_1d", 1, payoff_1d);
  bench_payoff(&mut group, "payoff_64_steps", 64, payoff_64_steps);
  group.finish();
}

fn bench_estimators<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let f = T::from_f64_fast;
  let mut group = c.benchmark_group(format!("mc_estimators/{precision}"));
  group
    .sample_size(15)
    .warm_up_time(Duration::from_millis(500))
    .measurement_time(Duration::from_secs(2));
  let payoff = |z: &Array1<T>| z[0].max(T::zero());
  for dim in [1, 7, 8, 16, 63, 256, 1024] {
    let seed = Deterministic::new(73);
    let shift = Array1::from_elem(dim, f(0.1) / T::from_usize_(dim).sqrt());
    group.throughput(Throughput::Elements(1_025));
    group.bench_with_input(BenchmarkId::new("importance", dim), &dim, |b, &d| {
      b.iter(|| {
        black_box(importance_sampling::estimate(
          1_025, d, payoff, &shift, &seed,
        ))
      })
    });
  }
  for n in [65, 8193, 65536] {
    let seed = Deterministic::new(73);
    group.throughput(Throughput::Elements(n as u64));
    group.bench_with_input(BenchmarkId::new("control", n), &n, |b, &n| {
      b.iter(|| {
        black_box(control_variates::estimate(
          n,
          1,
          payoff,
          |z| z[0],
          T::zero(),
          &seed,
        ))
      })
    });
  }
  for (n, dim) in [(65, 1), (8193, 1), (8193, 17), (65536, 1)] {
    let seed = Deterministic::new(73);
    group.throughput(Throughput::Elements(n as u64));
    group.bench_with_input(
      BenchmarkId::new("antithetic", format!("{n}x{dim}")),
      &n,
      |b, &n| b.iter(|| black_box(antithetic::estimate_par(n, dim, payoff, &seed))),
    );
  }
  for (n, dim) in [(129, 3), (8193, 1), (8193, 8), (8193, 64)] {
    let seed = Deterministic::new(73);
    group.throughput(Throughput::Elements(n as u64));
    group.bench_with_input(
      BenchmarkId::new("stratified", format!("{n}x{dim}")),
      &n,
      |b, &n| {
        b.iter(|| {
          black_box(stratified::estimate(
            n,
            dim,
            |z: &Array1<T>| z[0] + z[dim - 1],
            &seed,
          ))
        })
      },
    );
  }
  group.finish();
}

fn bench_mc(c: &mut Criterion) {
  bench_estimators::<f32>(c, "f32");
  bench_estimators::<f64>(c, "f64");
}

criterion_group!(benches, bench_antithetic, bench_mc);
criterion_main!(benches);
