//! Benchmarks for the `stats::filtering` module.

use std::hint::black_box;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use rand::distr::Distribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::SimdRng;
use stochastic_rs::stats::filtering::ParticleFilter;
use stochastic_rs::stats::filtering::ResamplingScheme;
use stochastic_rs::stats::filtering::UkfState;
use stochastic_rs::stats::filtering::UkfTuning;
use stochastic_rs::stats::filtering::particle::gaussian_random_walk_transition;
use stochastic_rs::stats::filtering::random_walk_metropolis;
use stochastic_rs::stats::filtering::unscented_kalman_step;
use stochastic_rs::stats::log_realized_variance_qml::LogRealizedVarianceQmlConfig;
use stochastic_rs::stats::log_realized_variance_qml::fit_log_realized_variance_qml;

fn bench_particle(c: &mut Criterion) {
  c.bench_function("particle_filter_n500_step", |b| {
    let init_fn =
      move |rng: &mut SimdRng| Array1::from(vec![SimdNormal::<f64>::new(0.0, 1.0).sample(rng)]);
    let transition = move |prev: ArrayView1<f64>, rng: &mut SimdRng| {
      Array1::from(vec![prev[0] + SimdNormal::<f64>::new(0.0, 1.0).sample(rng)])
    };
    let log_obs = |x: ArrayView1<f64>, y: ArrayView1<f64>| {
      let z = (y[0] - x[0]) / 0.3;
      -0.5 * z * z
    };
    let mut pf = ParticleFilter::new(500, init_fn, transition, log_obs, &Deterministic::new(11));
    let y = Array1::from(vec![0.0_f64]);
    b.iter(|| pf.step(y.view()));
  });
}

fn bench_resampling(c: &mut Criterion) {
  let mut group = c.benchmark_group("particle_filter_step");
  let y = ndarray::array![0.1];
  for n in [500, 4096] {
    group.throughput(Throughput::Elements(n as u64));
    for scheme in [
      ResamplingScheme::Systematic,
      ResamplingScheme::Stratified,
      ResamplingScheme::Multinomial,
    ] {
      let mut filter = ParticleFilter::new(
        n,
        |_| Array1::zeros(2),
        gaussian_random_walk_transition(ndarray::array![0.9, 0.5]),
        |x, y| -2.0 * (x[0] + x[1] - y[0]).powi(2),
        &Deterministic::new(99),
      );
      filter.resampling = scheme;
      filter.effective_threshold = n as f64 + 1.0;
      group.bench_function(BenchmarkId::new(scheme.to_string(), n), |b| {
        b.iter(|| black_box(filter.step(y.view())));
      });
    }
  }
  group.finish();
}

fn bench_log_rv(c: &mut Criterion) {
  let rv = Array1::from_shape_fn(512, |i| (-4.0 + (i as f64 * 0.107).sin()).exp());
  let cfg = LogRealizedVarianceQmlConfig::default();
  c.bench_function("log_rv_qml_512", |b| {
    b.iter(|| black_box(fit_log_realized_variance_qml(rv.view(), cfg).unwrap()));
  });
}

fn bench_mcmc(c: &mut Criterion) {
  let init = Array1::from(vec![0.0_f64]);
  let scale = Array1::from(vec![1.0_f64]);
  let log_target = |x: ArrayView1<f64>| -0.5 * x[0] * x[0];
  c.bench_function("metropolis_5k_after_burn1k", |b| {
    b.iter(|| {
      black_box(
        random_walk_metropolis(
          init.view(),
          log_target,
          scale.view(),
          5_000,
          1_000,
          &Deterministic::new(17),
        )
        .unwrap(),
      )
    });
  });
  let start = Array1::zeros(32);
  let scales = Array1::from_elem(32, 0.3);
  c.bench_function("metropolis_1k_dim32", |b| {
    b.iter(|| {
      black_box(
        random_walk_metropolis(
          start.view(),
          |x| -0.5 * x.dot(&x),
          scales.view(),
          1024,
          128,
          &Deterministic::new(17),
        )
        .unwrap(),
      )
    });
  });
}

fn bench_ukf(c: &mut Criterion) {
  let q = Array2::from_shape_vec((2, 2), vec![0.05_f64, 0.0, 0.0, 0.05]).unwrap();
  let r = Array2::from_shape_vec((1, 1), vec![0.5_f64]).unwrap();
  let transition = |x: ArrayView1<f64>| Array1::from(vec![x[0] + x[1] * 0.1, x[1]]);
  let measurement = |x: ArrayView1<f64>| Array1::from(vec![x[0]]);
  c.bench_function("ukf_step_state2_obs1", |b| {
    let mut state = UkfState::new(
      Array1::from(vec![0.0_f64, 0.0]),
      Array2::from_shape_vec((2, 2), vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap(),
    );
    let y = Array1::from(vec![0.0_f64]);
    b.iter(|| {
      state = unscented_kalman_step(
        &state,
        transition,
        measurement,
        q.view(),
        r.view(),
        y.view(),
        UkfTuning::default(),
      )
      .unwrap();
    });
  });
}

criterion_group!(
  benches,
  bench_particle,
  bench_resampling,
  bench_mcmc,
  bench_log_rv,
  bench_ukf
);
criterion_main!(benches);
