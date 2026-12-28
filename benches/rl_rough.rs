use std::hint::black_box;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::process::lfsm::Lfsm;
use stochastic_rs::stochastic::rough::LiftedHeston;
use stochastic_rs::stochastic::rough::rl_bs::RlBlackScholes;
use stochastic_rs::stochastic::rough::rl_fbm::RlFbm;
use stochastic_rs::stochastic::rough::rl_fou::RlFou;
use stochastic_rs::stochastic::rough::rl_heston::RlHeston;
use stochastic_rs::stochastic::traits::PathSampler;
use stochastic_rs::traits::FloatExt;
use stochastic_rs::traits::ProcessExt;

fn bench_rl_fbm_by_size(c: &mut Criterion) {
  let mut group = c.benchmark_group("RL_fBM_by_size");
  let hurst = 0.1f64;

  for &n in &[256_usize, 1024, 4096] {
    group.bench_with_input(BenchmarkId::new("bilokon_wong", n), &n, |b, &n| {
      let p = RlFbm::new(hurst, n, Some(1.0), None, Unseeded);
      b.iter(|| black_box(p.sample()));
    });
  }

  group.finish();
}

fn bench_rl_fbm_by_hurst(c: &mut Criterion) {
  let mut group = c.benchmark_group("RL_fBM_by_hurst");
  let n = 1024_usize;

  for &h in &[0.05_f64, 0.1, 0.2, 0.3, 0.45] {
    let label = format!("H={h:.2}");
    group.bench_with_input(BenchmarkId::new("bilokon_wong", &label), &h, |b, &h| {
      let p = RlFbm::new(h, n, Some(1.0), None, Unseeded);
      b.iter(|| black_box(p.sample()));
    });
  }

  group.finish();
}

fn bench_rl_fou_and_bs(c: &mut Criterion) {
  let n = 1024_usize;

  c.bench_function("RL_FOU/H=0.1", |b| {
    let p = RlFou::new(
      0.1_f64,
      2.0,
      0.0,
      0.25,
      n,
      Some(0.0),
      Some(1.0),
      None,
      Unseeded,
    );
    b.iter(|| black_box(p.sample()));
  });

  c.bench_function("RL_BlackScholes/H=0.3", |b| {
    let p = RlBlackScholes::new(0.3_f64, 100.0, 0.05, 0.2, n, Some(0.5), None, Unseeded);
    b.iter(|| black_box(p.sample()));
  });
}

fn bench_lifted_heston(c: &mut Criterion) {
  let mut group = c.benchmark_group("LiftedHeston");
  for factors in [4, 20, 64] {
    let model = LiftedHeston::new(
      0.1_f64, 100.0, 0.04, 1.0, 0.04, 0.15, -0.7, 0.0, 252, None, factors, 2.5, Unseeded,
    );
    group.bench_function(BenchmarkId::from_parameter(factors), |b| {
      b.iter(|| black_box(model.sample()));
    });
  }
  group.finish();
}

fn bench_rl_heston(c: &mut Criterion) {
  let mut group = c.benchmark_group("RL_Heston");

  for &n in &[256_usize, 512, 1024] {
    group.bench_with_input(BenchmarkId::new("H=0.12", n), &n, |b, &n| {
      let p = RlHeston::new(
        0.12_f64,
        100.0,
        0.04,
        0.1,
        0.3156,
        0.0331,
        -0.681,
        0.0,
        n,
        Some(1.0),
        None,
        Unseeded,
      );
      b.iter(|| black_box(p.sample()));
    });
  }

  group.finish();
}

/// `m` paths from `m` sequential `sample()` calls against one `sample_par(m)`.
fn bench_rl_fbm_throughput(c: &mut Criterion) {
  use criterion::Throughput;
  let mut group = c.benchmark_group("RL_fBM_throughput");
  let n = 1024_usize;
  let hurst = 0.1_f64;

  for &m in &[16_usize, 64, 256, 1024] {
    group.throughput(Throughput::Elements(m as u64));

    group.bench_with_input(BenchmarkId::new("sample_loop", m), &m, |b, &m| {
      let p = RlFbm::new(hurst, n, Some(1.0), None, Unseeded);
      b.iter(|| {
        for _ in 0..m {
          black_box(p.sample());
        }
      });
    });

    group.bench_with_input(BenchmarkId::new("sample_par", m), &m, |b, &m| {
      let p = RlFbm::new(hurst, n, Some(1.0), None, Unseeded);
      b.iter(|| black_box(p.sample_par(m)));
    });
  }

  group.finish();
}

fn bench_rl_heston_throughput(c: &mut Criterion) {
  use criterion::Throughput;
  let mut group = c.benchmark_group("RL_Heston_throughput");
  let n = 256_usize;

  for &m in &[16_usize, 256, 1024] {
    group.throughput(Throughput::Elements(m as u64));

    group.bench_with_input(BenchmarkId::new("sample_par", m), &m, |b, &m| {
      let p = RlHeston::new(
        0.12_f64,
        100.0,
        0.04,
        0.1,
        0.3156,
        0.0331,
        -0.681,
        0.0,
        n,
        Some(1.0),
        None,
        Unseeded,
      );
      b.iter(|| black_box(p.sample_par(m)));
    });
  }

  group.finish();
}

fn lfsm_history<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let f = T::from_f64_fast;
  let mut group = c.benchmark_group(format!("Lfsm/{precision}"));
  for steps in [256, 1024, 4096] {
    group.throughput(criterion::Throughput::Elements(steps as u64));
    let p = Lfsm::new(
      f(1.7),
      f(0.2),
      f(0.8),
      T::one(),
      steps + 1,
      None,
      None,
      Deterministic::new(73),
    );
    let fft = p.clone().fft_history();
    let mut direct = p.sampler();
    let mut fast = fft.sampler();
    let mut out = direct.sample();
    fast.sample_into(&mut out);
    group.bench_function(BenchmarkId::new("direct", steps), |b| {
      b.iter(|| direct.sample_into(black_box(&mut out)))
    });
    group.bench_function(BenchmarkId::new("fft", steps), |b| {
      b.iter(|| fast.sample_into(black_box(&mut out)))
    });
  }
  group.finish();
}

fn bench_lfsm_history(c: &mut Criterion) {
  lfsm_history::<f32>(c, "f32");
  lfsm_history::<f64>(c, "f64");
}

criterion_group!(
  benches,
  bench_lfsm_history,
  bench_rl_fbm_by_size,
  bench_rl_fbm_by_hurst,
  bench_rl_fou_and_bs,
  bench_lifted_heston,
  bench_rl_heston,
  bench_rl_fbm_throughput,
  bench_rl_heston_throughput
);
criterion_main!(benches);
