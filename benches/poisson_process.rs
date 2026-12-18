use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use rand_distr::Exp;
use rand_distr::Normal;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::ndarray::Array1;
use stochastic_rs::ndarray::Array2;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::params::Horizon;
use stochastic_rs::stochastic::process::CompoundPaths;
use stochastic_rs::stochastic::process::ccustom::CompoundCustom;
use stochastic_rs::stochastic::process::cpoisson::CompoundPoisson;
use stochastic_rs::stochastic::process::customjt::CustomJt;
use stochastic_rs::stochastic::process::multivariate_hawkes::MultivariateHawkes;
use stochastic_rs::stochastic::process::poisson::Poisson;
use stochastic_rs::stochastic::traits::PathSampler;
use stochastic_rs::traits::ProcessExt;

fn bench_poisson_process(c: &mut Criterion) {
  let mut group = c.benchmark_group("PoissonProcess");
  group.measurement_time(Duration::from_secs(3));
  group.warm_up_time(Duration::from_millis(500));

  for &n in &[4_000usize, 100_000usize] {
    let model = Poisson::<f64, _>::new(3.0, Horizon::Events(n), Unseeded);

    group.bench_with_input(BenchmarkId::new("sample_n", n), &n, |b, &_n| {
      b.iter(|| {
        let path = model.sample();
        black_box((path.len(), *path.last().unwrap_or(&0.0)))
      });
    });
  }

  for &(lambda, t_max) in &[(50.0_f64, 1.0_f64), (500.0_f64, 1.0_f64)] {
    let label = format!("lambda={lambda},t={t_max}");
    let model = Poisson::<f64, _>::new(lambda, Horizon::Until(t_max), Unseeded);

    group.bench_with_input(BenchmarkId::new("sample_tmax", &label), &label, |b, _| {
      b.iter(|| {
        let path = model.sample();
        black_box((path.len(), *path.last().unwrap_or(&0.0)))
      });
    });
  }

  for &n in &[4_000usize, 100_000usize] {
    let exp = Exp::new(3.0).expect("valid rate");
    let model = CustomJt::<f64, _, _>::new(Horizon::Events(n), exp, Unseeded);

    group.bench_with_input(BenchmarkId::new("customjt_n", n), &n, |b, &_n| {
      b.iter(|| {
        let path = model.sample();
        black_box((path.len(), *path.last().unwrap_or(&0.0)))
      });
    });
  }

  for &(lambda, t_max) in &[(50.0_f64, 1.0_f64), (500.0_f64, 1.0_f64)] {
    let exp = Exp::new(lambda).expect("valid rate");
    let label = format!("lambda={lambda},t={t_max}");
    let model = CustomJt::<f64, _, _>::new(Horizon::Until(t_max), exp, Unseeded);

    group.bench_with_input(BenchmarkId::new("customjt_tmax", &label), &label, |b, _| {
      b.iter(|| {
        let path = model.sample();
        black_box((path.len(), *path.last().unwrap_or(&0.0)))
      });
    });
  }

  for &n in &[4_000usize, 100_000usize] {
    let jump_dist = Normal::new(0.0, 1.0).expect("valid normal params");
    let poisson = Poisson::<f64, _>::new(3.0, Horizon::Events(n), Unseeded);
    let model = CompoundPoisson::new(jump_dist, poisson, Unseeded);

    group.bench_with_input(
      BenchmarkId::new("compound_poisson_sample", n),
      &n,
      |b, &_n| {
        b.iter(|| {
          let CompoundPaths {
            arrivals: p,
            jumps: j,
            ..
          } = model.sample();
          black_box((p.len(), j[j.len().saturating_sub(1)]))
        });
      },
    );
  }

  for &n in &[4_000usize, 100_000usize] {
    let jump_dist = Normal::new(0.0, 1.0).expect("valid normal params");
    let customjt_distribution = Exp::new(3.0).expect("valid rate");
    let customjt = CustomJt::<f64, _, _>::new(Horizon::Events(n), customjt_distribution, Unseeded);
    let model = CompoundCustom::new(jump_dist, customjt, Unseeded);

    group.bench_with_input(
      BenchmarkId::new("compound_custom_sample", n),
      &n,
      |b, &_n| {
        b.iter(|| {
          let CompoundPaths {
            arrivals: p,
            jumps: j,
            ..
          } = model.sample();
          black_box((p.len(), j[j.len().saturating_sub(1)]))
        });
      },
    );
  }

  group.finish();
}

fn bench_event_fills(c: &mut Criterion) {
  let mut group = c.benchmark_group("EventFill");
  let seed = || Deterministic::new(73);
  for (label, horizon) in [
    ("count", Horizon::Events(256)),
    ("time", Horizon::Until(1.0)),
  ] {
    let clock = Poisson::new(256.0_f64, horizon, Unseeded);
    let model = CompoundPoisson::new(SimdNormal::new(0.0, 1.0), clock, seed());
    let mut sampler = model.sampler();
    let mut out = sampler.sample();
    group.bench_function(BenchmarkId::new("compound", label), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)))
    });
  }
  group.throughput(Throughput::Elements(256));
  for (label, cross) in [("sparse", 0.0), ("dense", 0.05)] {
    let alpha = Array2::from_shape_fn((8, 8), |(i, j)| if i == j { 0.3 } else { cross });
    let beta = Array2::from_shape_fn((8, 8), |(i, j)| 1.5 + (i + j) as f64 * 0.1);
    let model = MultivariateHawkes::new(Array1::ones(8), alpha, beta, Horizon::Events(256), seed());
    let mut sampler = model.sampler();
    let mut out = sampler.sample();
    group.bench_function(BenchmarkId::new("hawkes", label), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)))
    });
  }
  group.finish();
}

criterion_group!(benches, bench_event_fills, bench_poisson_process);
criterion_main!(benches);
