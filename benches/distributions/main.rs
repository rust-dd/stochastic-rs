use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use rand_distr::Distribution;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::beta::SimdBeta;
use stochastic_rs::distributions::cauchy::SimdCauchy;
use stochastic_rs::distributions::chi_square::SimdChiSquared;
use stochastic_rs::distributions::exp::SimdExp;
use stochastic_rs::distributions::gamma::SimdGamma;
use stochastic_rs::distributions::generalized_hyperbolic::SimdGeneralizedHyperbolic;
use stochastic_rs::distributions::generalized_inverse_gauss::SimdGig;
use stochastic_rs::distributions::gev::SimdGev;
use stochastic_rs::distributions::gpd::SimdGpd;
use stochastic_rs::distributions::johnson_su::SimdJohnsonSu;
use stochastic_rs::distributions::lognormal::SimdLogNormal;
use stochastic_rs::distributions::non_central_chi_squared::SimdNonCentralChiSquared;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::distributions::pareto::SimdPareto;
use stochastic_rs::distributions::poisson::SimdPoisson;
use stochastic_rs::distributions::studentt::SimdStudentT;
use stochastic_rs::distributions::uniform::SimdUniform;
use stochastic_rs::distributions::variance_gamma::SimdVarianceGamma;
use stochastic_rs::distributions::weibull::SimdWeibull;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::SimdRng;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::traits::DistributionExt;
use stochastic_rs::traits::RealExt;

mod discrete;
mod heavy_tailed;
mod multivariate;
mod qmc;
mod streams;
mod truncated;

const SMALL: usize = 1_000;
const LARGE: usize = 100_000;
const SIZES: &[(&str, usize)] = &[("small", SMALL), ("large", LARGE)];

/// One group per law: the buffered stream, the scalar draw and a bulk fill, against `rand_distr`'s
/// law on `rand::rng()` (control) and on the same `SimdRng` as the scalar row.
macro_rules! bench_dist {
  ($fn_name:ident, $group_name:expr, $law_f32:expr, $law_f64:expr, $rand_f32:expr, $rand_f64:expr) => {
    fn $fn_name(c: &mut Criterion) {
      let mut group = c.benchmark_group($group_name);
      group.measurement_time(Duration::from_secs(3));
      group.warm_up_time(Duration::from_millis(500));

      for &(label, n) in SIZES {
        group.bench_with_input(BenchmarkId::new("seeded/f32", label), &n, |b, &n| {
          let mut dist = $law_f32.seeded(&Unseeded);
          b.iter(|| {
            let mut s = 0.0f32;
            for _ in 0..n {
              s += dist.sample();
            }
            black_box(s)
          });
        });
        group.bench_with_input(BenchmarkId::new("seeded/f64", label), &n, |b, &n| {
          let mut dist = $law_f64.seeded(&Unseeded);
          b.iter(|| {
            let mut s = 0.0f64;
            for _ in 0..n {
              s += dist.sample();
            }
            black_box(s)
          });
        });
        group.bench_with_input(BenchmarkId::new("scalar/f64", label), &n, |b, &n| {
          let mut rng = SimdRng::from_seed(7);
          let dist = $law_f64;
          b.iter(|| {
            let mut s = 0.0f64;
            for _ in 0..n {
              s += dist.sample(&mut rng);
            }
            black_box(s)
          });
        });
        group.bench_with_input(BenchmarkId::new("fill_slice/f32", label), &n, |b, &n| {
          let mut dist = $law_f32.seeded(&Unseeded);
          let mut out = vec![0.0f32; n];
          b.iter(|| {
            dist.fill_slice(&mut out);
            black_box(&out);
          });
        });
        group.bench_with_input(BenchmarkId::new("fill_slice/f64", label), &n, |b, &n| {
          let mut dist = $law_f64.seeded(&Unseeded);
          let mut out = vec![0.0f64; n];
          b.iter(|| {
            dist.fill_slice(&mut out);
            black_box(&out);
          });
        });
        group.bench_with_input(BenchmarkId::new("rand_distr/f32", label), &n, |b, &n| {
          let mut rng = rand::rng();
          let dist = $rand_f32;
          b.iter(|| {
            let mut s = 0.0f32;
            for _ in 0..n {
              s += dist.sample(&mut rng);
            }
            black_box(s)
          });
        });
        group.bench_with_input(BenchmarkId::new("rand_distr/f64", label), &n, |b, &n| {
          let mut rng = rand::rng();
          let dist = $rand_f64;
          b.iter(|| {
            let mut s = 0.0f64;
            for _ in 0..n {
              s += dist.sample(&mut rng);
            }
            black_box(s)
          });
        });
        group.bench_with_input(
          BenchmarkId::new("rand_distr_simdrng/f64", label),
          &n,
          |b, &n| {
            let mut rng = SimdRng::from_seed(7);
            let dist = $rand_f64;
            b.iter(|| {
              let mut s = 0.0f64;
              for _ in 0..n {
                s += dist.sample(&mut rng);
              }
              black_box(s)
            });
          },
        );
      }

      group.finish();
    }
  };
}

bench_dist!(
  bench_normal,
  "Normal",
  SimdNormal::<f32>::new(0.0, 1.0),
  SimdNormal::<f64>::new(0.0, 1.0),
  rand_distr::Normal::<f32>::new(0.0, 1.0).unwrap(),
  rand_distr::Normal::<f64>::new(0.0, 1.0).unwrap()
);

bench_dist!(
  bench_exp,
  "Exp",
  SimdExp::<f32>::new(1.5),
  SimdExp::<f64>::new(1.5),
  rand_distr::Exp::<f32>::new(1.5).unwrap(),
  rand_distr::Exp::<f64>::new(1.5).unwrap()
);

bench_dist!(
  bench_lognormal,
  "LogNormal",
  SimdLogNormal::<f32>::new(0.2, 0.8),
  SimdLogNormal::<f64>::new(0.2, 0.8),
  rand_distr::LogNormal::<f32>::new(0.2, 0.8).unwrap(),
  rand_distr::LogNormal::<f64>::new(0.2, 0.8).unwrap()
);

bench_dist!(
  bench_cauchy,
  "Cauchy",
  SimdCauchy::<f32>::new(0.0, 1.0),
  SimdCauchy::<f64>::new(0.0, 1.0),
  rand_distr::Cauchy::<f32>::new(0.0, 1.0).unwrap(),
  rand_distr::Cauchy::<f64>::new(0.0, 1.0).unwrap()
);

bench_dist!(
  bench_gamma,
  "Gamma",
  SimdGamma::<f32>::new(2.0, 2.0),
  SimdGamma::<f64>::new(2.0, 2.0),
  rand_distr::Gamma::<f32>::new(2.0, 2.0).unwrap(),
  rand_distr::Gamma::<f64>::new(2.0, 2.0).unwrap()
);

bench_dist!(
  bench_weibull,
  "Weibull",
  SimdWeibull::<f32>::new(1.0, 1.5),
  SimdWeibull::<f64>::new(1.0, 1.5),
  rand_distr::Weibull::<f32>::new(1.0, 1.5).unwrap(),
  rand_distr::Weibull::<f64>::new(1.0, 1.5).unwrap()
);

bench_dist!(
  bench_beta,
  "Beta",
  SimdBeta::<f32>::new(2.0, 2.0),
  SimdBeta::<f64>::new(2.0, 2.0),
  rand_distr::Beta::<f32>::new(2.0, 2.0).unwrap(),
  rand_distr::Beta::<f64>::new(2.0, 2.0).unwrap()
);

bench_dist!(
  bench_chi_squared,
  "ChiSquared",
  SimdChiSquared::<f32>::new(5.0),
  SimdChiSquared::<f64>::new(5.0),
  rand_distr::ChiSquared::<f32>::new(5.0).unwrap(),
  rand_distr::ChiSquared::<f64>::new(5.0).unwrap()
);

bench_dist!(
  bench_studentt,
  "StudentT",
  SimdStudentT::<f32>::new(5.0),
  SimdStudentT::<f64>::new(5.0),
  rand_distr::StudentT::<f32>::new(5.0).unwrap(),
  rand_distr::StudentT::<f64>::new(5.0).unwrap()
);

bench_dist!(
  bench_pareto,
  "Pareto",
  SimdPareto::<f32>::new(1.0, 1.5),
  SimdPareto::<f64>::new(1.0, 1.5),
  rand_distr::Pareto::<f32>::new(1.0, 1.5).unwrap(),
  rand_distr::Pareto::<f64>::new(1.0, 1.5).unwrap()
);

bench_dist!(
  bench_uniform,
  "Uniform",
  SimdUniform::<f32>::new(0.0, 1.0),
  SimdUniform::<f64>::new(0.0, 1.0),
  rand_distr::Uniform::<f32>::new(0.0, 1.0).unwrap(),
  rand_distr::Uniform::<f64>::new(0.0, 1.0).unwrap()
);

/// The per-point cost a likelihood or goodness-of-fit loop pays for a density, cdf or quantile.
fn bench_distribution_ext(c: &mut Criterion) {
  let mut group = c.benchmark_group("DistributionExt");
  group.measurement_time(Duration::from_secs(3));
  group.warm_up_time(Duration::from_millis(500));
  let xs = (0..4096)
    .map(|i| -4.0 + 8.0 * i as f64 / 4095.0)
    .collect::<Vec<_>>();
  let ps = (1..=4096).map(|i| i as f64 / 4097.0).collect::<Vec<_>>();
  let ks = (0..4096).map(|i| (i % 40) as f64).collect::<Vec<_>>();
  let normal = SimdNormal::<f64>::new(0.0, 1.0);
  let student = SimdStudentT::<f64>::new(5.0);
  let chi = SimdChiSquared::<f64>::new(5.0);
  let chi_60 = SimdChiSquared::<f64>::new(60.0);
  let johnson = SimdJohnsonSu::<f64>::new(0.5, 1.5, 0.0, 1.0);
  let gamma = SimdGamma::<f64>::new(2.0, 1.5);
  let gamma_30 = SimdGamma::<f64>::new(30.0, 1.5);
  let beta = SimdBeta::<f64>::new(2.0, 5.0);
  let beta_300 = SimdBeta::<f64>::new(300.0, 200.0);
  let poisson = SimdPoisson::<u32>::new(4.0);
  let gh = SimdGeneralizedHyperbolic::<f64>::new(1.0, 2.0, 0.5, 1.5, -0.2);
  let gig = SimdGig::<f64>::new(1.5, 2.0, 0.5);
  let vg = SimdVarianceGamma::<f64>::new(0.2, 0.3, 0.1, 0.0);
  let gh_ts = (0..4096)
    .map(|i| -2.4 + 3.8 * i as f64 / 4095.0)
    .collect::<Vec<_>>();
  let gig_ts = (0..4096)
    .map(|i| -2.0 + 2.2 * i as f64 / 4095.0)
    .collect::<Vec<_>>();
  group.bench_function("pdf/normal", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| normal.pdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("cdf/normal", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| normal.cdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("quantile/normal", |b| {
    b.iter(|| black_box(ps.iter().map(|&p| normal.quantile(p).unwrap()).sum::<f64>()))
  });
  group.bench_function("pdf/student_t", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| student.pdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("cdf/student_t", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| student.cdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("quantile/student_t", |b| {
    b.iter(|| {
      black_box(
        ps.iter()
          .map(|&p| student.quantile(p).unwrap())
          .sum::<f64>(),
      )
    })
  });
  group.bench_function("quantile/chi_square", |b| {
    b.iter(|| black_box(ps.iter().map(|&p| chi.quantile(p).unwrap()).sum::<f64>()))
  });
  group.bench_function("quantile/chi_square_k60", |b| {
    b.iter(|| black_box(ps.iter().map(|&p| chi_60.quantile(p).unwrap()).sum::<f64>()))
  });
  group.bench_function("pdf/beta", |b| {
    b.iter(|| black_box(ps.iter().map(|&x| beta.pdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("cdf/beta", |b| {
    b.iter(|| black_box(ps.iter().map(|&x| beta.cdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("quantile/beta", |b| {
    b.iter(|| black_box(ps.iter().map(|&p| beta.quantile(p).unwrap()).sum::<f64>()))
  });
  group.bench_function("cdf/beta_shape_300", |b| {
    b.iter(|| black_box(ps.iter().map(|&x| beta_300.cdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("quantile/beta_shape_300", |b| {
    b.iter(|| {
      black_box(
        ps.iter()
          .map(|&p| beta_300.quantile(p).unwrap())
          .sum::<f64>(),
      )
    })
  });
  group.bench_function("pdf/johnson_su", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| johnson.pdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("cdf/gamma", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| gamma.cdf(x.abs()).unwrap()).sum::<f64>()))
  });
  group.bench_function("cdf/gamma_shape_30", |b| {
    b.iter(|| {
      black_box(
        xs.iter()
          .map(|&x| gamma_30.cdf(45.0 + 8.0 * x).unwrap())
          .sum::<f64>(),
      )
    })
  });
  group.bench_function("pdf/poisson", |b| {
    b.iter(|| black_box(ks.iter().map(|&k| poisson.pdf(k).unwrap()).sum::<f64>()))
  });
  group.bench_function("pdf/generalized_hyperbolic", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| gh.pdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("pdf/gig", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| gig.pdf(x.abs()).unwrap()).sum::<f64>()))
  });
  group.bench_function("pdf/variance_gamma", |b| {
    b.iter(|| black_box(xs.iter().map(|&x| vg.pdf(x).unwrap()).sum::<f64>()))
  });
  group.bench_function("mgf/generalized_hyperbolic", |b| {
    b.iter(|| {
      black_box(
        gh_ts
          .iter()
          .map(|&t| gh.moment_generating_function(t).unwrap())
          .sum::<f64>(),
      )
    })
  });
  group.bench_function("mgf/gig", |b| {
    b.iter(|| {
      black_box(
        gig_ts
          .iter()
          .map(|&t| gig.moment_generating_function(t).unwrap())
          .sum::<f64>(),
      )
    })
  });
  group.finish();
}

/// `sample_ncp` below `df = 1` builds its Gamma law per draw, so this row pays a constructor assert
/// per sample.
fn bench_ncx2_per_draw_construction(c: &mut Criterion) {
  let mut group = c.benchmark_group("NonCentralChiSquared/sample_ncp");
  group.measurement_time(Duration::from_secs(3));
  group.warm_up_time(Duration::from_millis(500));
  for &(label, n) in SIZES {
    group.bench_with_input(BenchmarkId::new("df=0.5", label), &n, |b, &n| {
      let mut stream = SimdNonCentralChiSquared::<f64>::new(0.5).seeded(&Unseeded);
      b.iter(|| {
        let mut s = 0.0_f64;
        for _ in 0..n {
          s += stream.sample_ncp(1.5);
        }
        black_box(s)
      });
    });
  }
  group.finish();
}

fn bench_gev_gpd(c: &mut Criterion) {
  let mut group = c.benchmark_group("Gev");
  let gev = SimdGev::<f64>::new(0.0, 1.0, 0.3);
  group.bench_function("seeded/f64", |b| {
    let mut s = gev.seeded(&Deterministic::new(7));
    b.iter(|| black_box(s.sample()))
  });
  group.bench_function("fill_slice/f64/4096", |b| {
    let mut s = gev.seeded(&Deterministic::new(7));
    let mut out = vec![0.0_f64; 4096];
    b.iter(|| {
      s.fill_slice(&mut out);
      black_box(&out);
    })
  });
  group.finish();
  let mut group = c.benchmark_group("Gpd");
  let gpd = SimdGpd::<f64>::new(0.0, 1.0, 0.3);
  group.bench_function("seeded/f64", |b| {
    let mut s = gpd.seeded(&Deterministic::new(7));
    b.iter(|| black_box(s.sample()))
  });
  group.bench_function("fill_slice/f64/4096", |b| {
    let mut s = gpd.seeded(&Deterministic::new(7));
    let mut out = vec![0.0_f64; 4096];
    b.iter(|| {
      s.fill_slice(&mut out);
      black_box(&out);
    })
  });
  group.finish();
}

fn bench_fold(c: &mut Criterion) {
  let mut group = c.benchmark_group("Fold");
  let xs = (0..65_536)
    .map(|i| ((i * 7919) % 65_536) as f64 * 1e-3)
    .collect::<Vec<_>>();
  group.bench_function("max_or_nan_operator/65536", |b| {
    b.iter(|| black_box(xs.iter().copied().fold(f64::NEG_INFINITY, f64::max_or_nan)))
  });
  group.bench_function("max_or_nan_fold/65536", |b| {
    b.iter(|| black_box(f64::max_or_nan_fold(xs.iter().copied())))
  });
  group.finish();
}

fn bench_sink(c: &mut Criterion) {
  let mut group = c.benchmark_group("Sink");
  let law = SimdNormal::<f64>::new(0.0, 1.0);
  group.bench_function("sample_n/f64/16384", |b| {
    let mut s = law.seeded(&Deterministic::new(1));
    b.iter(|| black_box(s.sample_n(16_384)))
  });
  group.bench_function("sample_matrix/f64/128x128", |b| {
    let mut s = law.seeded(&Deterministic::new(1));
    b.iter(|| black_box(s.sample_matrix(128, 128)))
  });
  group.bench_function("sample_matrix/f64/1024x1024", |b| {
    let mut s = law.seeded(&Deterministic::new(1));
    b.iter(|| black_box(s.sample_matrix(1024, 1024)))
  });
  group.finish();
}

criterion_group!(
  benches,
  bench_normal,
  bench_exp,
  bench_lognormal,
  bench_cauchy,
  bench_gamma,
  bench_weibull,
  bench_beta,
  bench_chi_squared,
  bench_studentt,
  discrete::bench_poisson,
  discrete::bench_poisson_ptrs,
  bench_pareto,
  bench_uniform,
  streams::bench_uniform_streams,
  streams::bench_sampler_regimes,
  qmc::bench_points,
  heavy_tailed::bench_alpha_stable,
  heavy_tailed::bench_stable_costs,
  heavy_tailed::bench_nig,
  heavy_tailed::bench_inverse_gauss,
  heavy_tailed::bench_gig,
  heavy_tailed::bench_tempered_stable,
  heavy_tailed::bench_skew_t,
  discrete::bench_binomial,
  discrete::bench_hypergeometric,
  discrete::bench_geometric,
  multivariate::bench_wishart,
  multivariate::bench_cholesky_layouts,
  truncated::bench_truncated_exp,
  truncated::bench_truncated_gamma,
  truncated::bench_truncated_beta,
  truncated::bench_truncated_construct,
  bench_gev_gpd,
  truncated::bench_truncated_normal,
  bench_distribution_ext,
  truncated::bench_distribution_ext,
  bench_ncx2_per_draw_construction,
  bench_fold,
  bench_sink,
);

criterion_main!(benches);
