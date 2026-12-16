//! `sample_map` against a parallel fold over one-shot `sample()` calls, the numbers behind the
//! performance table of the website's process-ext concept page.

use std::hint::black_box;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use rayon::prelude::*;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::diffusion::gbm::Gbm;
use stochastic_rs::stochastic::params::VarianceBoundary;
use stochastic_rs::stochastic::process::lfsm::Lfsm;
use stochastic_rs::stochastic::traits::PathSampler;
use stochastic_rs::stochastic::volatility::fheston::Fheston;
use stochastic_rs::stochastic::volatility::heston2d::Heston2D;
use stochastic_rs::traits::FloatExt;
use stochastic_rs::traits::ProcessExt;

#[path = "sampler_compare/cpu.rs"]
mod cpu;

fn gbm(n: usize) -> Gbm<f64, Unseeded> {
  Gbm::<f64, _>::new(0.05, 0.2, n, 1.0, Some(1.0), Unseeded)
}

fn bench_compare(c: &mut Criterion) {
  let mut g = c.benchmark_group("cmp");
  g.sample_size(20);
  g.measurement_time(std::time::Duration::from_secs(3));
  g.warm_up_time(std::time::Duration::from_millis(500));

  for &n in &[64usize, 256, 1024] {
    let m = 262_144 / n;

    g.bench_with_input(BenchmarkId::new("par_fold", n), &n, |b, &n| {
      let p = gbm(n);
      b.iter(|| {
        let acc = (0..m)
          .into_par_iter()
          .map(|_| *p.sample().last().unwrap())
          .sum::<f64>();
        black_box(acc)
      });
    });

    g.bench_with_input(BenchmarkId::new("par_sample_map", n), &n, |b, &n| {
      let p = gbm(n);
      b.iter(|| {
        let acc = p.sample_map(m, |x| *x.last().unwrap()).iter().sum::<f64>();
        black_box(acc)
      });
    });
  }

  g.finish();
}

fn bench_terminal_tails(c: &mut Criterion) {
  let mut group = c.benchmark_group("cmp/terminal");
  group
    .sample_size(20)
    .measurement_time(std::time::Duration::from_secs(2))
    .warm_up_time(std::time::Duration::from_millis(500));
  for m in [448, 479, 480, 511, 512, 513, 4096] {
    let model = Gbm::<f64, _>::new(0.05, 0.2, 257, 100.0, None, Deterministic::new(42));
    let batched = model.clone();
    group.bench_function(BenchmarkId::new("sample_map", m), |b| {
      b.iter(|| model.sample_map(m, |x| x[256]))
    });
    group.bench_function(BenchmarkId::new("sample_terminal", m), |b| {
      b.iter(|| batched.sample_terminal(m))
    });
  }
  group.finish();
}

fn bench_paths<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let f = T::from_f64_fast;
  let mut group = c.benchmark_group(format!("paths/{precision}"));
  group
    .sample_size(10)
    .warm_up_time(std::time::Duration::from_millis(500))
    .measurement_time(std::time::Duration::from_secs(2));
  for steps in [64, 252, 1024] {
    let n = steps + 1;
    let seed = || Deterministic::new(73);
    group.throughput(Throughput::Elements(steps as u64));
    let fractional = Fheston::new(
      f(0.12),
      f(0.2),
      f(0.04),
      f(2.0),
      f(0.3),
      None,
      None,
      None,
      n,
      seed(),
    )
    .with_rho(f(-0.65));
    let mut sampler = fractional.sampler();
    let mut out = sampler.sample();
    group.bench_function(BenchmarkId::new("fheston", steps), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)))
    });
    let assets = Heston2D::new(
      [T::zero(); 2],
      [f(0.04); 2],
      [f(0.01); 2],
      [f(0.04); 2],
      [f(2.0); 2],
      [f(0.3); 2],
      [0.3, -0.5, 0.0, 0.0, -0.5, 0.3].map(f),
      n,
      None,
      VarianceBoundary::Absorption,
      seed(),
    );
    let mut sampler = assets.sampler();
    let mut out = sampler.sample();
    group.bench_function(BenchmarkId::new("heston2d", steps), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)))
    });
    let stable = Lfsm::new(f(1.7), f(0.2), f(0.8), T::one(), n, None, None, seed());
    let mut sampler = stable.sampler();
    let mut out = sampler.sample();
    group.bench_function(BenchmarkId::new("lfsm", steps), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)))
    });
  }
  group.finish();
}

fn bench_collection(c: &mut Criterion) {
  bench_paths::<f32>(c, "f32");
  bench_paths::<f64>(c, "f64");
  let mut group = c.benchmark_group("paths/chunks");
  group
    .sample_size(10)
    .warm_up_time(std::time::Duration::from_millis(500))
    .measurement_time(std::time::Duration::from_secs(2));
  for m in [32, 513, 8192] {
    let p = Gbm::new(0.05_f64, 0.2, 17, 100.0, None, Deterministic::new(17));
    group.throughput(Throughput::Elements(m as u64));
    group.bench_function(BenchmarkId::new("map", m), |b| {
      b.iter(|| p.sample_map(m, |x| x[16]))
    });
    group.bench_function(BenchmarkId::new("par", m), |b| b.iter(|| p.sample_par(m)));
    group.bench_function(BenchmarkId::new("try_par", m), |b| {
      b.iter(|| p.try_sample_par(m).unwrap())
    });
  }
  group.finish();
}

criterion_group!(
  benches,
  bench_compare,
  bench_terminal_tails,
  bench_collection,
  cpu::terminals,
  cpu::correlated,
  cpu::solvers,
  cpu::mlmc
);
criterion_main!(benches);
