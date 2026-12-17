use std::hint::black_box;
use std::time::Duration;

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use rand_distr::Distribution;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::ndarray::Array1;
use stochastic_rs::ndarray::Array2;
use stochastic_rs::ndarray::array;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::autoregressive::ar::Ar;
use stochastic_rs::stochastic::autoregressive::arima::Arima;
use stochastic_rs::stochastic::autoregressive::ma::Ma;
use stochastic_rs::stochastic::autoregressive::sarima::Sarima;
use stochastic_rs::stochastic::diffusion::cir::Cir;
use stochastic_rs::stochastic::diffusion::gbm::Gbm;
use stochastic_rs::stochastic::diffusion::multi_gbm::MultiGbm;
use stochastic_rs::stochastic::diffusion::ou::Ou;
use stochastic_rs::stochastic::diffusion::wishart::Wishart;
use stochastic_rs::stochastic::interest::lmm::Lmm;
use stochastic_rs::stochastic::jump::cgmy::Cgmy;
use stochastic_rs::stochastic::jump::cts::Cts;
use stochastic_rs::stochastic::mc::importance_sampling;
use stochastic_rs::stochastic::noise::gn::Gn;
use stochastic_rs::stochastic::noise::mcgns::Mcgns;
use stochastic_rs::stochastic::params::VarianceBoundary;
use stochastic_rs::stochastic::process::bm::Bm;
use stochastic_rs::stochastic::traits::PathSampler;
use stochastic_rs::stochastic::volatility::HestonPow;
use stochastic_rs::stochastic::volatility::heston::Euler;
use stochastic_rs::stochastic::volatility::heston::Heston;
use stochastic_rs::stochastic::volatility::heston_hull_white_2f::HestonHullWhite2F;
use stochastic_rs::stochastic::volatility::rough_bergomi::RoughBergomi;
use stochastic_rs::traits::FloatExt;
use stochastic_rs::traits::ProcessExt;

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[path = "common/backend.rs"]
mod backend;

fn bench_process_generation(c: &mut Criterion) {
  let mut group = c.benchmark_group("ProcessGeneration");
  group.measurement_time(Duration::from_secs(3));
  group.warm_up_time(Duration::from_millis(500));

  for &n in &[1_000usize, 100_000usize] {
    let std_dev = (1.0f64 / (n.saturating_sub(1).max(1) as f64)).sqrt();

    group.bench_with_input(BenchmarkId::new("normal/fill_slice", n), &n, |b, &n| {
      let mut dist = SimdNormal::<f64>::new(0.0, std_dev).seeded(&Unseeded);
      let mut out = vec![0.0f64; n.saturating_sub(1)];
      b.iter(|| {
        dist.fill_slice(&mut out);
        black_box(out[0])
      });
    });

    group.bench_with_input(
      BenchmarkId::new("normal/rand_distr_loop", n),
      &n,
      |b, &n| {
        let mut rng = rand::rng();
        let dist = rand_distr::Normal::<f64>::new(0.0, std_dev).unwrap();
        let mut out = vec![0.0f64; n.saturating_sub(1)];
        b.iter(|| {
          for x in &mut out {
            *x = dist.sample(&mut rng);
          }
          black_box(out[0])
        });
      },
    );

    group.bench_with_input(BenchmarkId::new("process/Gn.sample", n), &n, |b, &n| {
      let gn = Gn::<f64, _>::new(n.saturating_sub(1), Some(1.0), Unseeded);
      b.iter(|| black_box(gn.sample()));
    });

    group.bench_with_input(BenchmarkId::new("process/Bm.sample", n), &n, |b, &n| {
      let bm = Bm::<f64, _>::new(n, Some(1.0), Unseeded);
      b.iter(|| black_box(bm.sample()));
    });

    group.bench_with_input(BenchmarkId::new("process/Ou.sample", n), &n, |b, &n| {
      let ou = Ou::<f64, _>::new(2.0, 0.0, 0.2, n, Some(0.0), Some(1.0), Unseeded);
      b.iter(|| black_box(ou.sample()));
    });

    // The default boundary on a sub-Feller grid, so the step's boundary branch is taken.
    group.bench_with_input(BenchmarkId::new("process/Heston.sample", n), &n, |b, &n| {
      let (pow, boundary) = (HestonPow::Sqrt, VarianceBoundary::default());
      let heston = Heston::<f64>::new(
        100.0,
        0.05,
        0.4,
        0.2,
        0.6,
        -0.7,
        0.0,
        n,
        Some(5.0),
        pow,
        boundary,
        Unseeded,
      );
      b.iter(|| black_box(heston.sample()));
    });

    group.bench_with_input(BenchmarkId::new("process/Bm.old_style", n), &n, |b, &n| {
      let gn = Gn::<f64, _>::new(n.saturating_sub(1), Some(1.0), Unseeded);
      b.iter(|| {
        let inc = gn.sample();
        let mut bm = vec![0.0f64; n];
        for i in 1..n {
          bm[i] = bm[i - 1] + inc[i - 1];
        }
        black_box(bm[n - 1])
      });
    });

    group.bench_with_input(BenchmarkId::new("process/Ou.old_style", n), &n, |b, &n| {
      let gn = Gn::<f64, _>::new(n.saturating_sub(1), Some(1.0), Unseeded);
      let dt = gn.dt();
      b.iter(|| {
        let noise = gn.sample();
        let mut ou = vec![0.0f64; n];
        for i in 1..n {
          ou[i] = ou[i - 1] + 2.0 * (0.0 - ou[i - 1]) * dt + 0.2 * noise[i - 1];
        }
        black_box(ou[n - 1])
      });
    });

    group.bench_with_input(
      BenchmarkId::new("process/Bm.rand_baseline", n),
      &n,
      |b, &n| {
        let mut rng = rand::rng();
        let dist = rand_distr::Normal::<f64>::new(0.0, std_dev).unwrap();
        b.iter_batched_ref(
          || vec![0.0f64; n],
          |out| {
            let mut acc = 0.0f64;
            for item in out.iter_mut().take(n).skip(1) {
              acc += dist.sample(&mut rng);
              *item = acc;
            }
            black_box(*out.last().expect("n must be > 0"))
          },
          BatchSize::SmallInput,
        );
      },
    );

    let mut dist = SimdNormal::<f64>::new(0.0, std_dev).seeded(&Unseeded);
    let mut increments = vec![0.0f64; n.saturating_sub(1)];
    dist.fill_slice(&mut increments);

    group.bench_with_input(BenchmarkId::new("bm/cumsum_only", n), &n, |b, &n| {
      b.iter_batched_ref(
        || vec![0.0f64; n],
        |out| {
          let mut acc = 0.0f64;
          for (item, inc) in out.iter_mut().take(n).skip(1).zip(increments.iter()) {
            acc += *inc;
            *item = acc;
          }
          black_box(*out.last().expect("n must be > 0"))
        },
        BatchSize::SmallInput,
      );
    });
  }

  group.bench_function("process/Ar.sample", |b| {
    let ar = Ar::<f64, _>::new(array![0.5, -0.2], 1.0, 4096, None, Unseeded);
    b.iter(|| black_box(ar.sample()));
  });

  group.bench_function("process/Ma.sample", |b| {
    let ma = Ma::<f64, _>::new(array![0.4, -0.2], 1.0, 4096, Unseeded);
    b.iter(|| black_box(ma.sample()));
  });

  group.bench_function("process/Arima.sample", |b| {
    let arima = Arima::<f64, _>::new(array![0.5], array![0.3], 1, 1.0, 4096, Unseeded);
    b.iter(|| black_box(arima.sample()));
  });

  group.bench_function("process/Cts.sample", |b| {
    let cts = Cts::<f64, _>::new(4.0, 7.0, 0.6, 1_000, 1_024, Some(0.0), Some(1.0), Unseeded);
    b.iter(|| black_box(cts.sample()));
  });

  group.bench_function("process/Cgmy.sample", |b| {
    let cgmy = Cgmy::<f64, _>::new(
      0.5,
      4.0,
      7.0,
      0.6,
      1_000,
      1_024,
      Some(0.0),
      Some(1.0),
      Unseeded,
    );
    b.iter(|| black_box(cgmy.sample()));
  });

  group.finish();
}

/// The paper's experiment 4.2 parameters (the type's `Default`) under a pinned seed.
fn seeded_heston_hull_white_2f<T: FloatExt>() -> HestonHullWhite2F<T, Euler, Deterministic> {
  let d = HestonHullWhite2F::<T>::default();
  let rho = d.rho().clone();
  HestonHullWhite2F::new(
    d.s0(),
    d.v0(),
    d.kappa(),
    d.theta(),
    d.sigma(),
    d.theta_r().clone(),
    d.a(),
    d.sigma1(),
    d.sigma2(),
    d.b(),
    rho,
    d.r0(),
    d.n(),
    d.t(),
    Deterministic::new(42),
  )
}

fn bench_heston_hull_white_2f(c: &mut Criterion) {
  let mut group = c.benchmark_group("HestonHullWhite2F");
  for &n in &[256usize, 4_096] {
    group.throughput(Throughput::Elements(n as u64));
    // Built outside `b.iter`: construction and the Cholesky factorisation are not measured.
    let euler = seeded_heston_hull_white_2f::<f64>().with_points(n);
    group.bench_with_input(BenchmarkId::new("euler/sample", n), &n, |b, _| {
      b.iter(|| black_box(euler.sample()));
    });
    let qe = euler.clone().qe();
    group.bench_with_input(BenchmarkId::new("qe/sample", n), &n, |b, _| {
      b.iter(|| black_box(qe.sample()));
    });
  }
  let euler = seeded_heston_hull_white_2f::<f64>();
  let qe = euler.clone().qe();
  group.throughput(Throughput::Elements(1_000 * 252));
  group.bench_function("euler/sample_par/1000", |b| {
    b.iter(|| black_box(euler.sample_par(1_000)));
  });
  group.bench_function("qe/sample_par/1000", |b| {
    b.iter(|| black_box(qe.sample_par(1_000)));
  });
  #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
  {
    use stochastic_rs::stochastic::device::Metal;
    let euler = seeded_heston_hull_white_2f::<f32>().on::<Metal>();
    let qe = seeded_heston_hull_white_2f::<f32>().qe().on::<Metal>();
    group.throughput(Throughput::Elements(100_000 * 252));
    let check = std::sync::Once::new();
    group.bench_function("euler/metal/sample_par/100000", |b| {
      check.call_once(|| backend::verify(&euler, euler.backend()));
      b.iter(|| black_box(euler.sample_par(100_000)));
    });
    let check = std::sync::Once::new();
    group.bench_function("qe/metal/sample_par/100000", |b| {
      check.call_once(|| backend::verify(&qe, qe.backend()));
      b.iter(|| black_box(qe.sample_par(100_000)));
    });
  }
  group.finish();
}

fn bench_correlated<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let mut group = c.benchmark_group(format!("CorrelatedPaths/{precision}"));
  group.measurement_time(Duration::from_secs(3));
  group.warm_up_time(Duration::from_millis(500));
  let f = T::from_f64_fast;
  for (k, n) in [
    (2, 256),
    (8, 252),
    (32, 256),
    (64, 256),
    (32, 4000),
    (32, 4096),
  ] {
    let rho = Array2::from_shape_fn((k, k), |(i, j)| if i == j { T::one() } else { f(0.25) });
    let noise = Mcgns::new(rho.clone(), n, None, Deterministic::new(11));
    let gbm = MultiGbm::new(
      Array1::from_elem(k, f(0.04)),
      Array1::from_elem(k, f(0.2)),
      rho,
      n + 1,
      Array1::from_elem(k, f(100.0)),
      None,
      Deterministic::new(11),
    );
    let shape = format!("{k}x{n}");
    group.throughput(Throughput::Elements((k * n) as u64));
    group.bench_function(BenchmarkId::new("Mcgns", &shape), |b| {
      b.iter(|| black_box(noise.sample()));
    });
    group.bench_function(BenchmarkId::new("MultiGbm", &shape), |b| {
      b.iter(|| black_box(gbm.sample()));
    });
    let mut sampler = gbm.sampler();
    let mut out = sampler.sample();
    group.bench_function(BenchmarkId::new("MultiGbmInto", &shape), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)));
    });
  }
  for d in [2, 3, 4, 8] {
    let drift = Array2::from_shape_fn((d, d), |(i, j)| if i == j { f(-0.5) } else { f(0.02) });
    let vol = Array2::from_shape_fn((d, d), |(i, j)| if i == j { f(0.3) } else { f(0.01) });
    let x = Array2::from_shape_fn((d, d), |(i, j)| if i == j { T::one() } else { f(0.1) });
    let wishart = Wishart::new(
      f(d as f64 + 0.5),
      drift,
      vol,
      x,
      257,
      None,
      Deterministic::new(11),
    );
    group.throughput(Throughput::Elements(256));
    group.bench_function(BenchmarkId::new("Wishart", d), |b| {
      b.iter(|| black_box(wishart.sample()));
    });
  }
  let seed = Deterministic::new(11);
  for d in [1, 16, 256] {
    let shift = Array1::from_elem(d, f(0.01));
    group.throughput(Throughput::Elements(128));
    group.bench_function(BenchmarkId::new("ImportanceSampling", d), |b| {
      b.iter(|| {
        black_box(importance_sampling::estimate(
          128,
          d,
          |x| x[0],
          &shift,
          &seed,
        ))
      });
    });
  }
  group.finish();
}

fn bench_correlated_paths(c: &mut Criterion) {
  bench_correlated::<f32>(c, "f32");
  bench_correlated::<f64>(c, "f64");
}

fn bench_heston_reuse<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let mut group = c.benchmark_group(format!("HestonReuse/{precision}"));
  let f = T::from_f64_fast;
  for n in [64, 257, 1025] {
    let h = Heston::new(
      f(100.0),
      f(0.05),
      f(0.4),
      f(0.2),
      f(0.6),
      f(-0.7),
      f(0.03),
      n,
      Some(f(5.0)),
      HestonPow::Sqrt,
      VarianceBoundary::default(),
      Deterministic::new(31),
    );
    let mut sampler = h.sampler();
    let mut out = sampler.sample();
    group.bench_function(BenchmarkId::new("euler", n), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)))
    });
    let qe = h.qe();
    let mut sampler = qe.sampler();
    group.bench_function(BenchmarkId::new("qe", n), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut out)))
    });
  }
  group.finish();
}

fn bench_heston_samplers(c: &mut Criterion) {
  bench_heston_reuse::<f32>(c, "f32");
  bench_heston_reuse::<f64>(c, "f64");
}

fn terminal_paths<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let mut group = c.benchmark_group(format!("TerminalPaths/{precision}"));
  group
    .sample_size(20)
    .measurement_time(Duration::from_secs(2))
    .warm_up_time(Duration::from_millis(500));
  let f = T::from_f64_fast;
  let seed = || Deterministic::new(31);
  for (m, n) in [(4096, 257), (1024, 1025)] {
    let size = format!("{m}x{n}");
    group.throughput(Throughput::Elements(m as u64));
    let g = Gbm::new(f(0.03), f(0.2), n, f(100.0), None, seed());
    let ou = Ou::new(f(2.0), f(0.04), f(0.1), n, Some(f(0.06)), None, seed());
    let cir = Cir::new(
      f(2.0),
      f(0.04),
      f(0.1),
      n,
      Some(f(0.06)),
      None,
      VarianceBoundary::default(),
      seed(),
    );
    let h = Heston::new(
      f(100.0),
      f(0.04),
      f(2.0),
      f(0.04),
      f(0.4),
      f(-0.7),
      f(0.03),
      n,
      None,
      HestonPow::Sqrt,
      VarianceBoundary::default(),
      seed(),
    );
    let last = |path: &Array1<T>| path[n - 1];
    group.bench_function(BenchmarkId::new("gbm_map", &size), |b| {
      b.iter(|| g.sample_map(m, last))
    });
    group.bench_function(BenchmarkId::new("gbm_terminal", &size), |b| {
      b.iter(|| g.sample_terminal(m))
    });
    group.bench_function(BenchmarkId::new("heston_map", &size), |b| {
      b.iter(|| h.sample_map(m, |x| last(&x[0])))
    });
    group.bench_function(BenchmarkId::new("heston_terminal", &size), |b| {
      b.iter(|| h.sample_terminal_spot(m))
    });
    group.bench_function(BenchmarkId::new("ou_map", &size), |b| {
      b.iter(|| ou.sample_map(m, last))
    });
    group.bench_function(BenchmarkId::new("ou_terminal", &size), |b| {
      b.iter(|| ou.sample_terminal(m))
    });
    group.bench_function(BenchmarkId::new("cir_map", &size), |b| {
      b.iter(|| cir.sample_map(m, last))
    });
    group.bench_function(BenchmarkId::new("cir_terminal", &size), |b| {
      b.iter(|| cir.sample_terminal(m))
    });
  }
  group.finish();
}

fn bench_terminal_paths(c: &mut Criterion) {
  terminal_paths::<f32>(c, "f32");
  terminal_paths::<f64>(c, "f64");
}

fn lmm_paths<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let mut group = c.benchmark_group(format!("Lmm/{precision}"));
  group.warm_up_time(Duration::from_millis(500));
  group.measurement_time(Duration::from_secs(3));
  group.sample_size(20);
  for m in [8, 32, 128] {
    let f = T::from_f64_fast;
    let model = Lmm::new(
      Array1::from_shape_fn(m + 1, |i| f(i as f64 * 0.25)),
      Array1::from_elem(m, f(0.03)),
      Array1::from_elem(m, f(0.2)),
      65,
      None,
      Deterministic::new(11),
    );
    group.throughput(Throughput::Elements((m * 64) as u64));
    let mut path = Array2::zeros((m, 65));
    let mut independent = model.sampler();
    group.bench_function(BenchmarkId::new("independent", m), |b| {
      b.iter(|| independent.sample_into(black_box(&mut path)))
    });
    let mut rho = Array2::from_elem((m, m), f(0.35));
    rho.diag_mut().fill(T::one());
    let correlated = model.with_correlation(rho);
    let mut sampler = correlated.sampler();
    group.bench_function(BenchmarkId::new("correlated", m), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut path)))
    });
    group.bench_function(BenchmarkId::new("one_shot", m), |b| {
      b.iter(|| correlated.sample())
    });
  }
  group.finish();
}

fn rough_paths<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let f = T::from_f64_fast;
  for (method, fft) in [("direct", false), ("fft", true)] {
    let mut group = c.benchmark_group(format!("RoughBergomi/{precision}/{method}"));
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(10);
    for steps in [64, 256, 1024, 4096] {
      let n = steps + 1;
      let model = RoughBergomi::new(
        f(0.1),
        f(0.4),
        f(0.2),
        f(100.0),
        f(0.01),
        f(-0.6),
        n,
        None,
        Deterministic::new(11),
      )
      .with_fft_history(fft);
      group.throughput(Throughput::Elements(steps as u64));
      let mut sampler = model.sampler();
      let mut path = std::array::from_fn(|_| Array1::zeros(n));
      group.bench_function(BenchmarkId::new("warm", steps), |b| {
        b.iter(|| sampler.sample_into(black_box(&mut path)))
      });
      group.bench_function(BenchmarkId::new("one_shot", steps), |b| {
        b.iter(|| model.sample())
      });
      if steps == 1024 {
        group.throughput(Throughput::Elements(128 * steps as u64));
        group.bench_function(BenchmarkId::new("map_128", steps), |b| {
          b.iter(|| model.sample_map(128, |[s, _]| s[steps]))
        });
      }
    }
    group.finish();
  }
}

fn bench_rough_bergomi(c: &mut Criterion) {
  rough_paths::<f32>(c, "f32");
  rough_paths::<f64>(c, "f64");
}

fn bench_lmm(c: &mut Criterion) {
  lmm_paths::<f32>(c, "f32");
  lmm_paths::<f64>(c, "f64");
}

fn bench_integrated_series(c: &mut Criterion) {
  let mut group = c.benchmark_group("IntegratedSeries");
  for n in [7, 257, 4096] {
    group.throughput(Throughput::Elements(n as u64));
    let seed = || Deterministic::new(73);
    let ar = array![0.3_f64, 0.15];
    let ma = array![-0.2];
    let arima = Arima::new(ar.clone(), ma.clone(), 2, 1.0, n, seed());
    let sarima = Sarima::new(ar, ma, array![0.2], array![0.1], 2, 1, 12, 1.0, n, seed());
    let mut a = arima.sampler();
    let mut s = sarima.sampler();
    let mut out = Array1::zeros(n);
    group.bench_function(BenchmarkId::new("arima", n), |b| {
      b.iter(|| a.sample_into(black_box(&mut out)))
    });
    group.bench_function(BenchmarkId::new("sarima", n), |b| {
      b.iter(|| s.sample_into(black_box(&mut out)))
    });
  }
  group.finish();
}

criterion_group!(
  benches,
  bench_integrated_series,
  bench_rough_bergomi,
  bench_lmm,
  bench_terminal_paths,
  bench_heston_samplers,
  bench_process_generation,
  bench_correlated_paths,
  bench_heston_hull_white_2f
);
criterion_main!(benches);
