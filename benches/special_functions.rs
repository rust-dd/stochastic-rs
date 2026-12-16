use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use stochastic_rs::distributions::generalized_hyperbolic::SimdGeneralizedHyperbolic;
use stochastic_rs::distributions::special::bessel_ie;
use stochastic_rs::distributions::special::bessel_ke;
use stochastic_rs::distributions::special::gamma;
use stochastic_rs::distributions::special::ln_bessel_ie;
use stochastic_rs::distributions::special::ln_bessel_ke;
use stochastic_rs::stochastic::diffusion::cir::Cir;
use stochastic_rs::traits::DistributionExt;

fn bench_gamma(c: &mut Criterion) {
  let mut group = c.benchmark_group("special/gamma");
  group.measurement_time(Duration::from_secs(3));
  for x in [0.4, 1.4, -0.4, 30.5] {
    group.bench_with_input(BenchmarkId::from_parameter(x), &x, |b, &x| {
      b.iter(|| gamma(black_box(x)))
    });
  }
  group.finish();
}

fn bench_bessel_i(c: &mut Criterion) {
  let mut group = c.benchmark_group("special/bessel_ie");
  group.measurement_time(Duration::from_secs(3));
  for (region, nu, x) in [
    ("series", 0.78, 1.0),
    ("temme", 0.78, 40.0),
    ("hankel", 4.0, 5_065.0),
    ("cir_daily", 44.0, 10_124.0),
    ("uniform", 1_999.0, 2_452.0),
    ("reflection", -0.78, 4.3),
  ] {
    group.bench_function(region, |b| {
      b.iter(|| bessel_ie(black_box(nu), black_box(x)))
    });
  }
  group.bench_function("ln_uniform", |b| {
    b.iter(|| ln_bessel_ie(black_box(1_999.0), black_box(89.5)))
  });
  group.finish();
}

fn bench_bessel_k(c: &mut Criterion) {
  let mut group = c.benchmark_group("special/bessel_ke");
  group.measurement_time(Duration::from_secs(3));
  for (nu, x) in [(0.5, 2.0), (12.0, 0.7), (100.0, 50.0), (1000.0, 1000.0)] {
    group.bench_with_input(
      BenchmarkId::from_parameter(format!("nu={nu},x={x}")),
      &(nu, x),
      |b, &(nu, x)| b.iter(|| bessel_ke(black_box(nu), black_box(x))),
    );
  }
  group.finish();
}

fn bench_bessel_boundaries(c: &mut Criterion) {
  let mut group = c.benchmark_group("special/boundary");
  group
    .sample_size(15)
    .warm_up_time(Duration::from_millis(80))
    .measurement_time(Duration::from_millis(250));
  for (region, nu, x) in [
    ("tiny", 0.25_f64, 1e-307_f64),
    ("series", 0.75, 2.0),
    ("reflection", -0.75, 2.0),
    ("hankel", 0.75, 50.0),
    ("order_hankel", 14.0, 98.0),
    ("debye", 50.0, 20.0),
    ("large", 0.25, 2.0_f64.powi(1023)),
  ] {
    let order = region == "debye";
    let at = if order { nu } else { x };
    for (side, v) in [
      ("below", at.next_down()),
      ("at", at),
      ("above", at.next_up()),
    ] {
      let pair = if order { (v, x) } else { (nu, v) };
      for (name, f) in [
        ("ie", bessel_ie as fn(f64, f64) -> f64),
        ("ln_ie", ln_bessel_ie),
        ("ke", bessel_ke),
        ("ln_ke", ln_bessel_ke),
      ] {
        group.bench_with_input(
          BenchmarkId::new(format!("{region}/{side}"), name),
          &pair,
          |b, &(nu, x)| b.iter(|| f(black_box(nu), black_box(x))),
        );
      }
    }
  }
  group.finish();
}

fn bench_likelihoods(c: &mut Criterion) {
  let mut group = c.benchmark_group("special/likelihood");
  group
    .warm_up_time(Duration::from_millis(250))
    .measurement_time(Duration::from_secs(1));
  let cir = Cir::<f64>::default();
  for t in [1.0 / 252.0, 0.25, 1.0] {
    group.bench_with_input(BenchmarkId::new("cir", t), &t, |b, &t| {
      b.iter(|| cir.transition_ln_pdf(black_box(t), black_box(0.04), black_box(0.041)))
    });
  }
  for delta in [0.2, 1.0, 10.0] {
    let gh = SimdGeneralizedHyperbolic::<f64>::new(-0.75, 2.0, 0.25, delta, 0.0);
    group.bench_with_input(BenchmarkId::new("gh", delta), &gh, |b, law| {
      b.iter(|| law.pdf(black_box(0.1)).unwrap().ln())
    });
  }
  group.finish();
}

criterion_group!(
  benches,
  bench_gamma,
  bench_bessel_i,
  bench_bessel_k,
  bench_bessel_boundaries,
  bench_likelihoods
);
criterion_main!(benches);
