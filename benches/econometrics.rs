//! Benchmarks for the `stats::econometrics` module.

use std::hint::black_box;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stats::acf::acf;
use stochastic_rs::stats::econometrics::EngleGrangerConfig;
use stochastic_rs::stats::econometrics::GaussianHmm;
use stochastic_rs::stats::econometrics::cusum;
use stochastic_rs::stats::econometrics::engle_granger_test;
use stochastic_rs::stats::econometrics::fit_vecm;
use stochastic_rs::stats::econometrics::granger_causality_test;
use stochastic_rs::stats::econometrics::johansen_test;
use stochastic_rs::stats::econometrics::pelt;
use stochastic_rs::stats::kde::GaussianKde;
use stochastic_rs::stats::spectral::PeriodogramConfig;
use stochastic_rs::stats::spectral::periodogram_fft;
use stochastic_rs::stats::stationarity::LagSelection;
use stochastic_rs::stats::stationarity::adf::AdfConfig;
use stochastic_rs::stats::stationarity::adf::adf_test;
use stochastic_rs::stats::stationarity::cusum::CusumConfig;
use stochastic_rs::stats::stationarity::cusum::cusum_test;

fn random_walk(seed: u64, n: usize, sigma: f64) -> Array1<f64> {
  let mut dist = SimdNormal::<f64>::new(0.0, sigma).seeded(&Deterministic::new(seed));
  let mut steps = vec![0.0_f64; n];
  dist.fill_slice(&mut steps);
  let mut out = Array1::<f64>::zeros(n);
  for i in 1..n {
    out[i] = out[i - 1] + steps[i];
  }
  out
}

fn iid_normal(seed: u64, n: usize) -> Array1<f64> {
  let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed));
  let mut buf = vec![0.0_f64; n];
  dist.fill_slice(&mut buf);
  Array1::from(buf)
}

fn bench_changepoint(c: &mut Criterion) {
  let s = iid_normal(7, 5_000);
  c.bench_function("cusum_5k", |b| {
    b.iter(|| black_box(cusum(s.view(), 0.5, 5.0).unwrap()));
  });
  c.bench_function("pelt_5k", |b| {
    b.iter(|| black_box(pelt(s.view(), 5.0, 10).unwrap()));
  });
}

fn bench_stationarity(c: &mut Criterion) {
  let n = 4097;
  let y = random_walk(91, n, 1.0);
  let mut design = Array2::ones((n, 3));
  design.column_mut(1).assign(&iid_normal(93, n));
  design.column_mut(2).assign(&iid_normal(95, n));
  c.bench_function("recursive_cusum_4097x3", |b| {
    b.iter(|| black_box(cusum_test(y.view(), design.view(), CusumConfig::default()).unwrap()));
  });
  let mut group = c.benchmark_group("adf_4097");
  for max_lags in [4, 12, 24] {
    let cfg = AdfConfig {
      lag_selection: LagSelection::Aic,
      max_lags: Some(max_lags),
      ..Default::default()
    };
    group.bench_function(BenchmarkId::new("aic", max_lags), |b| {
      b.iter(|| black_box(adf_test(y.view(), cfg).unwrap()));
    });
  }
  group.finish();
}

fn bench_cointegration(c: &mut Criterion) {
  let x = random_walk(11, 1_000, 1.0);
  let mut dist = SimdNormal::<f64>::new(0.0, 0.05).seeded(&Deterministic::new(13));
  let mut eps = vec![0.0_f64; 1_000];
  dist.fill_slice(&mut eps);
  let y: Array1<f64> = (0..1_000)
    .map(|i| 1.0 + 1.2 * x[i] + eps[i])
    .collect::<Vec<_>>()
    .into();
  c.bench_function("engle_granger_1k", |b| {
    b.iter(|| {
      black_box(engle_granger_test(y.view(), x.view(), EngleGrangerConfig::default()).unwrap())
    });
  });
  let z = random_walk(17, 500, 1.0);
  let mut s = Array2::<f64>::zeros((500, 3));
  for i in 0..500 {
    s[[i, 0]] = x[i];
    s[[i, 1]] = y[i];
    s[[i, 2]] = z[i];
  }
  c.bench_function("johansen_500x3", |b| {
    b.iter(|| black_box(johansen_test(s.view(), 2).unwrap()));
  });
  c.bench_function("vecm_500x3_rank1", |b| {
    b.iter(|| black_box(fit_vecm(s.view(), 2, 1).unwrap()));
  });
  let mut panel = Array2::zeros((1500, 10));
  for (j, mut column) in panel.columns_mut().into_iter().enumerate() {
    column.assign(&random_walk(j as u64 + 51, 1500, 1.0));
  }
  c.bench_function("johansen_1500x10_lag5", |b| {
    b.iter(|| black_box(johansen_test(panel.view(), 5).unwrap()));
  });
  c.bench_function("vecm_1500x10_lag5_rank5", |b| {
    b.iter(|| black_box(fit_vecm(panel.view(), 5, 5).unwrap()));
  });
}

fn bench_granger(c: &mut Criterion) {
  let x = iid_normal(21, 2_000);
  let y = iid_normal(23, 2_000);
  c.bench_function("granger_2k_lag4", |b| {
    b.iter(|| black_box(granger_causality_test(y.view(), x.view(), 4, 0.05).unwrap()));
  });
}

fn bench_hmm(c: &mut Criterion) {
  let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(31));
  let mut buf = vec![0.0_f64; 1_000];
  dist.fill_slice(&mut buf);
  let obs = Array1::from(buf);
  c.bench_function("hmm_baum_welch_2state_1k", |b| {
    b.iter(|| {
      let mut hmm = GaussianHmm::new(
        Array1::from(vec![0.5, 0.5]),
        Array2::from_shape_vec((2, 2), vec![0.9, 0.1, 0.1, 0.9]).unwrap(),
        Array1::from(vec![-1.0, 1.0]),
        Array1::from(vec![1.0, 1.0]),
      );
      black_box(hmm.baum_welch(obs.view(), 20, 1e-6).unwrap())
    });
  });
}

fn bench_series(c: &mut Criterion) {
  let mut group = c.benchmark_group("sample_statistics");
  let mut normal = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(13));
  let x = normal.sample_n(4096);
  for h in [7, 8, 64, 256, 1024] {
    group.bench_function(format!("acf_4096_{h}"), |b| {
      b.iter(|| acf(black_box(x.view()), h).unwrap())
    });
  }
  for (n, nfft) in [(1023, 1023), (4096, 4096), (4096, 8192)] {
    let signal = x.slice(ndarray::s![..n]);
    let cfg = PeriodogramConfig {
      nfft: Some(nfft),
      ..Default::default()
    };
    group.bench_function(format!("periodogram_{n}_{nfft}"), |b| {
      b.iter(|| periodogram_fft(black_box(signal), cfg).unwrap())
    });
  }
  let kde = GaussianKde::new(x.view(), 0.13).unwrap();
  for m in [16, 64, 256, 512] {
    let q = Array1::linspace(-4.0, 4.0, m);
    group.bench_function(format!("kde_4096_{m}"), |b| {
      b.iter(|| kde.evaluate_array(black_box(q.view())))
    });
  }
  group.finish();
}

criterion_group!(
  benches,
  bench_series,
  bench_changepoint,
  bench_stationarity,
  bench_cointegration,
  bench_granger,
  bench_hmm
);
criterion_main!(benches);
