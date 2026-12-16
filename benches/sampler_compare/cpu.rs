use std::cell::RefCell;
use std::hint::black_box;

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::Seeded;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::ndarray::Array1;
use stochastic_rs::ndarray::array;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::diffusion::gbm::Gbm;
use stochastic_rs::stochastic::diffusion::gbm_log::GbmLog;
use stochastic_rs::stochastic::interest::hjm::Hjm;
use stochastic_rs::stochastic::interest::hull_white_2f::HullWhite2F;
use stochastic_rs::stochastic::jump::bates::Bates;
use stochastic_rs::stochastic::mc::Welford;
use stochastic_rs::stochastic::mc::mlmc::Mlmc;
use stochastic_rs::stochastic::params::Drift;
use stochastic_rs::stochastic::params::VarianceBoundary;
use stochastic_rs::stochastic::sde::NoiseModel;
use stochastic_rs::stochastic::sde::Sde;
use stochastic_rs::stochastic::sde::SdeMethod;
use stochastic_rs::stochastic::traits::PathSampler;
use stochastic_rs::stochastic::volatility::HestonPow;
use stochastic_rs::stochastic::volatility::bergomi::Bergomi;
use stochastic_rs::stochastic::volatility::double_heston::DoubleHeston;
use stochastic_rs::stochastic::volatility::heston::Heston;
use stochastic_rs::stochastic::volatility::sabr::Sabr;
use stochastic_rs::traits::ProcessExt;

fn seed() -> Deterministic {
  Deterministic::new(73)
}

pub(super) fn terminals(c: &mut Criterion) {
  let mut group = c.benchmark_group("cpu_paths/terminal");
  let payoff = |s: f64| (s - 100.0).max(0.0) * (-0.05_f64).exp();
  for (m, steps) in [(65_536, 16), (4096, 256)] {
    let n = steps + 1;
    let size = format!("{m}x{steps}");
    let gbm = Gbm::new(0.05, 0.2, n, 100.0, None, seed());
    let streaming = gbm.clone();
    let log = GbmLog::new(Drift::Mu(0.05), 0.2, n, 100.0, None, seed());
    group.throughput(Throughput::Elements(m as u64));
    group.bench_function(BenchmarkId::new("materialized", &size), |b| {
      b.iter(|| {
        let mut stats = Welford::default();
        stats.extend(gbm.sample_terminal(m).into_iter().map(payoff));
        stats
      })
    });
    group.bench_function(BenchmarkId::new("ordered", &size), |b| {
      b.iter(|| streaming.estimate_terminal(m, payoff))
    });
    group.bench_function(BenchmarkId::new("log_stepwise", &size), |b| {
      b.iter(|| log.sample_terminal(m))
    });
    group.bench_function(BenchmarkId::new("log_exact", &size), |b| {
      b.iter(|| log.sample_terminal_exact(m))
    });
  }
  group.finish();

  let mut group = c.benchmark_group("cpu_paths/qe");
  for (kind, sigma) in [("quadratic", 0.2), ("mixed", 1.0)] {
    let h = Heston::new(
      100.0_f64,
      0.04,
      2.0,
      0.04,
      sigma,
      -0.7,
      0.05,
      65,
      None,
      HestonPow::Sqrt,
      VarianceBoundary::FullTruncation,
      seed(),
    )
    .qe();
    let terminal = h.clone();
    group.throughput(Throughput::Elements(4096));
    group.bench_function(BenchmarkId::new("map", kind), |b| {
      b.iter(|| h.sample_map(4096, |p| p[0][64]))
    });
    group.bench_function(BenchmarkId::new("terminal", kind), |b| {
      b.iter(|| terminal.sample_terminal_spot(4096))
    });
  }
  group.finish();
}

fn reuse<P: ProcessExt<f64>>(c: &mut Criterion, name: &str, steps: usize, model: P) {
  let mut group = c.benchmark_group(format!("cpu_paths/reuse/{name}"));
  let mut sampler = model.sampler();
  let mut out = sampler.sample();
  group.throughput(Throughput::Elements(steps as u64));
  group.bench_function(BenchmarkId::from_parameter(steps), |b| {
    b.iter(|| sampler.sample_into(black_box(&mut out)))
  });
  group.finish();
}

pub(super) fn correlated(c: &mut Criterion) {
  for steps in [64, 252, 1024] {
    let n = steps + 1;
    let boundary = VarianceBoundary::FullTruncation;
    let a = (|t| t) as fn(f64) -> f64;
    let p = (|t, u| t + u) as fn(f64, f64) -> f64;
    reuse(
      c,
      "sabr",
      steps,
      Sabr::new(0.7, 0.6, -0.4, n, Some(100.0), Some(0.2), None, seed()),
    );
    reuse(
      c,
      "bergomi",
      steps,
      Bergomi::new(0.3, 0.2, 100.0, 0.05, -0.4, n, None, seed()),
    );
    reuse(
      c,
      "double_heston",
      steps,
      DoubleHeston::new(
        100.0,
        0.02,
        0.02,
        3.0,
        0.02,
        0.4,
        -0.7,
        0.5,
        0.02,
        0.2,
        0.3,
        0.05,
        n,
        None,
        boundary,
        seed(),
      ),
    );
    reuse(
      c,
      "bates",
      steps,
      Bates::new(
        Drift::Mu(0.05),
        0.3,
        0.01,
        0.04,
        1.0,
        0.2,
        -0.4,
        SimdNormal::new(0.01, 0.05),
        n,
        100.0,
        0.04,
        None,
        boundary,
        seed(),
      ),
    );
    reuse(
      c,
      "hull_white_2f",
      steps,
      HullWhite2F::new(a, 0.4, 0.1, 0.05, 0.3, 0.3, Some(0.02), None, n, seed()),
    );
    reuse(
      c,
      "hjm",
      steps,
      Hjm::new(
        a,
        a,
        p,
        p,
        p,
        p,
        p,
        n,
        Some(0.03),
        Some(1.0),
        Some(0.02),
        None,
        seed(),
      ),
    );
  }
}

pub(super) fn solvers(c: &mut Criterion) {
  let mut group = c.benchmark_group("cpu_paths/srk");
  let x0 = array![1.0, 2.0];
  for (name, noise, hursts) in [
    ("gaussian", NoiseModel::Gaussian, None),
    (
      "fractional",
      NoiseModel::Fractional,
      Some(array![0.55, 0.65]),
    ),
  ] {
    let sde = Sde::new(
      |x: &Array1<f64>, t| array![0.02 * x[0], x[1] - t],
      |x: &Array1<f64>, t| array![[0.1 * x[0], t * 0.1], [0.2, 0.2 * x[1]]],
      noise,
      hursts,
    );
    for k in [2, 4] {
      group.bench_function(BenchmarkId::new(name, k), |b| {
        let seed = seed();
        b.iter(|| {
          let method = if k == 2 {
            SdeMethod::SRK2
          } else {
            SdeMethod::SRK4
          };
          sde.solve(&x0, 0.0, 1.0, 128, 8, method, &seed)
        })
      });
      if name == "gaussian" {
        group.bench_function(BenchmarkId::new("callbacks_only", k), |b| {
          b.iter(|| {
            for i in 0..8 * 128 * k {
              let t = black_box(i as f64 / 128.0);
              black_box((sde.drift)(black_box(&x0), t));
              black_box((sde.diffusion)(black_box(&x0), t));
            }
          })
        });
      }
    }
  }
  group.finish();
}

type NormalStream = RefCell<Seeded<SimdNormal<f64>>>;

fn level_draws(
  stream: &NormalStream,
  level: usize,
  count: usize,
) -> impl Iterator<Item = f64> + '_ {
  let fine = 2 << level;
  let dt = 1.0 / fine as f64;
  let root = dt.sqrt();
  let mut z = Array1::zeros(fine);
  let mut normal = stream.borrow_mut();
  (0..count).map(move |_| {
    let z = z.as_slice_mut().unwrap();
    normal.fill_slice(z);
    let (mut a, mut b) = (100.0, 100.0);
    for pair in z.as_chunks::<2>().0 {
      for q in pair {
        a += 0.05 * a * dt + 0.2 * a * root * q;
      }
      if level > 0 {
        b += 0.05 * b * (2.0 * dt) + 0.2 * b * root * (pair[0] + pair[1]);
      }
    }
    (-0.05_f64).exp() * ((a - 100.0).max(0.0) - (b - 100.0).max(0.0))
  })
}

pub(super) fn mlmc(c: &mut Criterion) {
  let mut group = c.benchmark_group("cpu_paths/mlmc");
  let normal = || RefCell::new(SimdNormal::<f64>::new(0.0, 1.0).seeded(&seed()));
  for level in [0, 4] {
    let stream = normal();
    let draws = Array1::from_iter(level_draws(&stream, level, 4096));
    group.bench_function(BenchmarkId::new("sample", level), |b| {
      b.iter(|| {
        level_draws(&stream, level, 4096).for_each(|x| {
          black_box(x);
        })
      })
    });
    group.bench_function(BenchmarkId::new("aggregate", level), |b| {
      b.iter(|| {
        let mut stats = Welford::default();
        stats.extend(black_box(&draws).iter().copied());
        stats
      })
    });
  }
  for epsilon in [0.25, 0.1] {
    let model = Mlmc::new(epsilon, 2, 8, 128);
    group.bench_function(BenchmarkId::new("materialized", epsilon), |b| {
      b.iter_batched(
        normal,
        |stream| model.estimate(|l, n| Array1::from_iter(level_draws(&stream, l, n))),
        BatchSize::SmallInput,
      )
    });
    group.bench_function(BenchmarkId::new("streaming", epsilon), |b| {
      b.iter_batched(
        normal,
        |stream| model.estimate_iter(|l, n| level_draws(&stream, l, n)),
        BatchSize::SmallInput,
      )
    });
  }
  group.finish();
}
