//! Realized-volatility benches: RV, semivariance, skewness on 50k returns, bipower / MedRV / BNS /
//! Lee-Mykland jump tests, Parzen kernel, pre-averaging and TSRV / MSRV on 50k-tick paths.

use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use ndarray::Array1;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stats::realized::KernelType;
use stochastic_rs::stats::realized::bipower_variation;
use stochastic_rs::stats::realized::bns_jump_test;
use stochastic_rs::stats::realized::kernel::parzen_default_bandwidth;
use stochastic_rs::stats::realized::lee_mykland_test;
use stochastic_rs::stats::realized::medrv;
use stochastic_rs::stats::realized::multi_scale_rv;
use stochastic_rs::stats::realized::pre_averaged_variance;
use stochastic_rs::stats::realized::pre_averaging::pre_averaged_variance_with_block;
use stochastic_rs::stats::realized::realized_kernel;
use stochastic_rs::stats::realized::realized_kurtosis;
use stochastic_rs::stats::realized::realized_semivariance;
use stochastic_rs::stats::realized::realized_skewness;
use stochastic_rs::stats::realized::realized_variance;
use stochastic_rs::stats::realized::two_scale_rv;

fn iid_returns(n: usize, std: f64, seed: u64) -> Array1<f64> {
  let mut dist = SimdNormal::<f64>::new(0.0, std).seeded(&Deterministic::new(seed));
  let mut out = Array1::<f64>::zeros(n);
  dist.fill_slice(out.as_slice_mut().unwrap());
  out
}

fn noisy_price_path(n: usize, sigma: f64, omega: f64, seed: u64) -> Array1<f64> {
  let mut dx = SimdNormal::<f64>::new(0.0, sigma).seeded(&Deterministic::new(seed));
  let mut dn = SimdNormal::<f64>::new(0.0, omega).seeded(&Deterministic::new(seed.wrapping_add(1)));
  let mut steps = vec![0.0_f64; n];
  dx.fill_slice(&mut steps);
  let mut noise = vec![0.0_f64; n + 1];
  dn.fill_slice(&mut noise);
  let mut x = vec![0.0_f64; n + 1];
  for i in 1..=n {
    x[i] = x[i - 1] + steps[i - 1];
  }
  let y: Vec<f64> = x
    .iter()
    .zip(noise.iter())
    .map(|(&xv, &nv)| xv + nv)
    .collect();
  Array1::from(y)
}

fn bench_variance(c: &mut Criterion) {
  let r = iid_returns(50_000, 0.001, 1);
  c.bench_function("realized_variance_50k", |b| {
    b.iter(|| std::hint::black_box(realized_variance(r.view())));
  });
  c.bench_function("realized_semivariance_50k", |b| {
    b.iter(|| std::hint::black_box(realized_semivariance(r.view(), 0.0)));
  });
  c.bench_function("realized_skewness_50k", |b| {
    b.iter(|| std::hint::black_box(realized_skewness(r.view())));
  });
  c.bench_function("realized_kurtosis_50k", |b| {
    b.iter(|| std::hint::black_box(realized_kurtosis(r.view())));
  });
}

fn bench_bipower(c: &mut Criterion) {
  let r = iid_returns(50_000, 0.001, 3);
  c.bench_function("bipower_variation_50k", |b| {
    b.iter(|| std::hint::black_box(bipower_variation(r.view())));
  });
  c.bench_function("medrv_50k", |b| {
    b.iter(|| std::hint::black_box(medrv(r.view())));
  });
  c.bench_function("bns_jump_test_50k", |b| {
    b.iter(|| std::hint::black_box(bns_jump_test(r.view(), 0.05).unwrap()));
  });
  c.bench_function("lee_mykland_50k_k270", |b| {
    b.iter(|| std::hint::black_box(lee_mykland_test(r.view(), 270, 0.01).unwrap()));
  });
}

fn bench_kernel(c: &mut Criterion) {
  let r = iid_returns(50_000, 0.001, 5);
  let h = parzen_default_bandwidth(50_000, 0.5);
  c.bench_function("realized_kernel_parzen_50k", |b| {
    b.iter(|| std::hint::black_box(realized_kernel(r.view(), KernelType::Parzen, h)));
  });
}

fn bench_noise_robust(c: &mut Criterion) {
  let y = noisy_price_path(50_000, 0.0005, 0.0001, 7);
  let dy = Array1::from_iter((1..y.len()).map(|i| y[i] - y[i - 1]));
  c.bench_function("pre_averaged_variance_50k", |b| {
    b.iter(|| std::hint::black_box(pre_averaged_variance(dy.view(), 1.0 / 3.0)));
  });
  for block in [31, 32, 111] {
    c.bench_function(&format!("pre_average_block_50k_{block}"), |b| {
      b.iter(|| pre_averaged_variance_with_block(std::hint::black_box(dy.view()), block))
    });
  }
  c.bench_function("two_scale_rv_50k", |b| {
    b.iter(|| std::hint::black_box(two_scale_rv(y.view(), 20)));
  });
  c.bench_function("multi_scale_rv_50k", |b| {
    b.iter(|| std::hint::black_box(multi_scale_rv(y.view(), 12)));
  });
}

criterion_group!(
  benches,
  bench_variance,
  bench_bipower,
  bench_kernel,
  bench_noise_robust
);
criterion_main!(benches);
