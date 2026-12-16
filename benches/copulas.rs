//! Copula hot paths: conditional-inversion sampling (closed form, Brent, Marshall–Olkin atom),
//! elliptical, vine and nested Clayton samplers and cdfs, nested density, fits, τ matrix, GoF.

use std::hint::black_box;
use std::time::Duration;

use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use ndarray::Array2;
use stochastic_rs::copulas::bivariate::BivariateFamily;
use stochastic_rs::copulas::bivariate::amh::Amh;
use stochastic_rs::copulas::bivariate::bb1::Bb1;
use stochastic_rs::copulas::bivariate::bb7::Bb7;
use stochastic_rs::copulas::bivariate::clayton::Clayton;
use stochastic_rs::copulas::bivariate::fgm::Fgm;
use stochastic_rs::copulas::bivariate::frank::Frank;
use stochastic_rs::copulas::bivariate::galambos::Galambos;
use stochastic_rs::copulas::bivariate::gaussian::GaussianCopula;
use stochastic_rs::copulas::bivariate::gumbel::Gumbel;
use stochastic_rs::copulas::bivariate::husler_reiss::HuslerReiss;
use stochastic_rs::copulas::bivariate::marshall_olkin::MarshallOlkin;
use stochastic_rs::copulas::bivariate::plackett::Plackett;
use stochastic_rs::copulas::bivariate::t_copula::TCopula;
use stochastic_rs::copulas::correlation::kendall_tau;
use stochastic_rs::copulas::empirical::EmpiricalCopula2D;
use stochastic_rs::copulas::gof::GofConfig;
use stochastic_rs::copulas::gof::gof_cramer_von_mises;
use stochastic_rs::copulas::gof::gof_cramer_von_mises_parallel;
use stochastic_rs::copulas::gof::pseudo_observations;
use stochastic_rs::copulas::multivariate::cvine::CVine;
use stochastic_rs::copulas::multivariate::dvine::DVine;
use stochastic_rs::copulas::multivariate::dvine::PairCopula;
use stochastic_rs::copulas::multivariate::fit::SelectionCriterion;
use stochastic_rs::copulas::multivariate::fit::VineStructure;
use stochastic_rs::copulas::multivariate::fit::fit_vine;
use stochastic_rs::copulas::multivariate::gaussian::GaussianMultivariate;
use stochastic_rs::copulas::multivariate::nac::NacNode;
use stochastic_rs::copulas::multivariate::nac::NestedArchimedean;
use stochastic_rs::copulas::multivariate::t::TMultivariate;
use stochastic_rs::distributions::DistributionExt;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::chi_square::SimdChiSquared;
use stochastic_rs::distributions::linalg::spd_cholesky_lower;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::distributions::studentt::SimdStudentT;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::traits::BivariateExt;
use stochastic_rs::traits::MultivariateExt;

fn corr(d: usize) -> Array2<f64> {
  Array2::from_shape_fn((d, d), |(i, j)| {
    if i == j {
      1.0
    } else {
      0.5_f64.powi((i as i32 - j as i32).abs())
    }
  })
}

fn queries(d: usize) -> Array2<f64> {
  Array2::from_shape_fn((16, d), |(i, j)| 0.1 + 0.05 * ((i + 3 * j) % 16) as f64)
}

fn dvine(d: usize) -> DVine {
  let trees = (0..d - 1)
    .map(|m| {
      let pair = if m == 0 {
        PairCopula::Gaussian { rho: 0.5 }
      } else {
        PairCopula::Independence
      };
      vec![pair; d - 1 - m]
    })
    .collect();
  DVine::new(d, trees).unwrap()
}

/// BB1 (Clayton–Gumbel) on the first tree: no Gumbel pair exists, and BB1's `h_inverse` is a Brent
/// solve.
fn cvine_bb1(d: usize) -> CVine {
  let trees = (0..d - 1)
    .map(|m| {
      let pair = if m == 0 {
        PairCopula::Bb1 {
          theta: 0.8,
          delta: 1.6,
        }
      } else {
        PairCopula::Independence
      };
      vec![pair; d - 1 - m]
    })
    .collect();
  CVine::new(d, trees).unwrap()
}

fn nac_d4() -> NestedArchimedean {
  let root = NacNode {
    theta: 1.5,
    leaves: vec![],
    children: vec![
      NacNode::leaf_group(3.0, vec![0, 1]),
      NacNode::leaf_group(2.5, vec![2, 3]),
    ],
  };
  NestedArchimedean::new(BivariateFamily::Gumbel, root, 4).unwrap()
}

/// `nac_d4`'s Kendall τ (1/3; 2/3 and 0.6) on Clayton generators.
fn nac_clayton_d4() -> NestedArchimedean {
  let root = NacNode {
    theta: 1.0,
    leaves: vec![],
    children: vec![
      NacNode::leaf_group(4.0, vec![0, 1]),
      NacNode::leaf_group(3.0, vec![2, 3]),
    ],
  };
  NestedArchimedean::new(BivariateFamily::Clayton, root, 4).unwrap()
}

fn bivariate_sample(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/bivariate_sample");
  let clayton = Clayton::new(2.0);
  group.bench_function("clayton_n10k", |b| {
    b.iter(|| clayton.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let frank = Frank::new(4.0);
  group.bench_function("frank_n2k", |b| {
    b.iter(|| frank.sample(2_000, &Deterministic::new(42)).unwrap())
  });
  let gaussian = GaussianCopula::new(0.5);
  group.bench_function("gaussian_n10k", |b| {
    b.iter(|| gaussian.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let gumbel = Gumbel::new(2.0);
  group.bench_function("gumbel_brent_n2k", |b| {
    b.iter(|| gumbel.sample(2_000, &Deterministic::new(42)).unwrap())
  });
  let husler_reiss = HuslerReiss::new(1.5);
  group.bench_function("husler_reiss_brent_n2k", |b| {
    b.iter(|| husler_reiss.sample(2_000, &Deterministic::new(42)).unwrap())
  });
  let bb1 = Bb1::new(0.8, 1.6);
  group.bench_function("bb1_brent_n2k", |b| {
    b.iter(|| bb1.sample(2_000, &Deterministic::new(42)).unwrap())
  });
  let bb7 = Bb7::new(1.7, 0.9);
  group.bench_function("bb7_brent_n2k", |b| {
    b.iter(|| bb7.sample(2_000, &Deterministic::new(42)).unwrap())
  });
  let mo = MarshallOlkin::new(0.3, 0.6);
  group.bench_function("marshall_olkin_n10k", |b| {
    b.iter(|| mo.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let amh = Amh::new(0.5);
  group.bench_function("amh_n10k", |b| {
    b.iter(|| amh.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let fgm = Fgm::new(0.5);
  group.bench_function("fgm_n10k", |b| {
    b.iter(|| fgm.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let plackett = Plackett::new(3.0);
  group.bench_function("plackett_n10k", |b| {
    b.iter(|| plackett.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let t = TCopula::new(0.5, 4.0);
  group.bench_function("t_copula_n256", |b| {
    b.iter(|| t.sample(256, &Deterministic::new(42)).unwrap())
  });
  group.finish();
}

fn student_sampling(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/student");
  for (n, d) in [(257, 3), (4096, 8)] {
    let seed = Deterministic::new(11);
    let rho = Array2::from_shape_fn((d, d), |(i, j)| if i == j { 1.0 } else { 0.25 });
    let lower = spd_cholesky_lower(rho.view()).unwrap();
    let copula = TMultivariate::new(rho, 5.0);
    group.bench_function(format!("sample/{n}x{d}"), |b| {
      b.iter(|| copula.sample(n, &seed).unwrap())
    });
    let mut normal = SimdNormal::new(0.0, 1.0).seeded(&seed);
    let mut draws = Array2::zeros((n, d));
    let mut correlated = || {
      let (bulk, tail) = draws.as_slice_mut().unwrap().split_at_mut(n * d / 64 * 64);
      normal.fill_slice(bulk);
      for z in tail {
        *z = normal.sample();
      }
      draws.dot(&lower.t())
    };
    group.bench_function(format!("correlate/{n}x{d}"), |b| b.iter(&mut correlated));
    let mut chi = SimdChiSquared::new(5.0).seeded(&seed);
    group.bench_function(format!("chi_square/{n}"), |b| {
      b.iter(|| {
        for _ in 0..n {
          black_box(chi.sample());
        }
      })
    });
    let mut inputs = correlated();
    for mut row in inputs.rows_mut() {
      row *= 1.0 / (chi.sample() / 5.0_f64).max(1e-300).sqrt();
    }
    let law = SimdStudentT::new(5.0);
    group.bench_function(format!("cdf/{n}x{d}"), |b| {
      b.iter(|| {
        for &x in &inputs {
          black_box(law.cdf(x).unwrap());
        }
      })
    });
  }
  group.finish();
}

fn multivariate_sample(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/multivariate_sample");
  for d in [8, 32] {
    let gaussian = GaussianMultivariate::new(corr(d));
    let seed = Deterministic::new(42);
    group.bench_function(format!("gaussian_d{d}_n4096"), |b| {
      b.iter(|| gaussian.sample(4096, &seed).unwrap())
    });
  }
  let gaussian = GaussianMultivariate::new(corr(5));
  group.bench_function("gaussian_d5_n10k", |b| {
    b.iter(|| gaussian.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let t = TMultivariate::new(corr(5), 5.0);
  group.bench_function("t_d5_n10k", |b| {
    b.iter(|| t.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let vine = dvine(4);
  group.bench_function("dvine_d4_n10k", |b| {
    b.iter(|| vine.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  let nac = nac_clayton_d4();
  group.bench_function("nac_clayton_nested_d4_n10k", |b| {
    b.iter(|| nac.sample(10_000, &Deterministic::new(42)).unwrap())
  });
  group.finish();
}

fn bivariate_cdf(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/bivariate_cdf");
  group.sample_size(20);
  let q = queries(2);
  let gaussian = GaussianCopula::new(0.5);
  group.bench_function("gaussian_16q", |b| {
    b.iter(|| gaussian.cdf(q.view()).unwrap())
  });
  let t = TCopula::new(0.5, 5.0);
  group.bench_function("t_16q", |b| b.iter(|| t.cdf(q.view()).unwrap()));
  group.finish();
}

fn multivariate_cdf(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/multivariate_cdf");
  group.sample_size(20);
  let q = queries(3);
  let gaussian = GaussianMultivariate::new(corr(3));
  group.bench_function("gaussian_d3_16q", |b| {
    b.iter(|| gaussian.cdf(q.view()).unwrap())
  });
  let t = TMultivariate::new(corr(3), 5.0);
  group.bench_function("t_d3_16q", |b| b.iter(|| t.cdf(q.view()).unwrap()));
  let vine = dvine(3);
  group.bench_function("dvine_d3_16q", |b| b.iter(|| vine.cdf(q.view()).unwrap()));
  let (cvine, q4) = (cvine_bb1(4), queries(4));
  group.bench_function("cvine_d4_16q", |b| b.iter(|| cvine.cdf(q4.view()).unwrap()));
  group.finish();
}

fn multivariate_pdf(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/multivariate_pdf");
  group.sample_size(20);
  let nac = nac_d4();
  let data = pseudo_observations(nac.sample(1_000, &Deterministic::new(1)).unwrap().view());
  group.bench_function("nac_pdf_d4_n1k", |b| {
    b.iter(|| nac.pdf(data.view()).unwrap())
  });
  let clayton = nac_clayton_d4();
  let clayton_data = pseudo_observations(
    clayton
      .sample(1_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("nac_clayton_pdf_d4_n1k", |b| {
    b.iter(|| clayton.pdf(clayton_data.view()).unwrap())
  });
  group.finish();
}

fn fit(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/fit");
  group.sample_size(20);
  group.measurement_time(Duration::from_secs(9));
  let clayton = Clayton::new(2.0);
  let pairs = pseudo_observations(
    clayton
      .sample(2_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("clayton_fit_n2k", |b| {
    b.iter(|| {
      let mut fitted = Clayton::default();
      fitted.fit(pairs.view()).unwrap()
    })
  });
  let plackett = Plackett::new(3.0);
  let plackett_pairs = pseudo_observations(
    plackett
      .sample(2_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("plackett_fit_n2k", |b| {
    b.iter(|| {
      let mut fitted = Plackett::default();
      fitted.fit(plackett_pairs.view()).unwrap()
    })
  });
  let frank_pairs = pseudo_observations(
    Frank::new(4.0)
      .sample(2_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("frank_fit_n2k", |b| {
    b.iter(|| {
      let mut fitted = Frank::default();
      fitted.fit(frank_pairs.view()).unwrap()
    })
  });
  let galambos_pairs = pseudo_observations(
    Galambos::new(1.5)
      .sample(2_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("galambos_fit_n2k", |b| {
    b.iter(|| {
      let mut fitted = Galambos::default();
      fitted.fit(galambos_pairs.view()).unwrap()
    })
  });
  let husler_reiss_pairs = pseudo_observations(
    HuslerReiss::new(1.5)
      .sample(2_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("husler_reiss_fit_n2k", |b| {
    b.iter(|| {
      let mut fitted = HuslerReiss::default();
      fitted.fit(husler_reiss_pairs.view()).unwrap()
    })
  });
  let data = pseudo_observations(
    dvine(4)
      .sample(1_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("vine_fit_d4_n1k", |b| {
    b.iter(|| {
      fit_vine(
        data.view(),
        VineStructure::DVine,
        BivariateFamily::VINE_CANDIDATES,
        SelectionCriterion::Aic,
      )
      .unwrap()
    })
  });
  group.bench_function("kendall_tau_d4_n1k", |b| {
    b.iter(|| kendall_tau(data.view()).unwrap())
  });
  group.bench_function("gaussian_fit_d4_n1k", |b| {
    b.iter(|| {
      let mut fitted = GaussianMultivariate::default();
      fitted.fit(data.view()).unwrap()
    })
  });
  group.bench_function("t_fit_d4_n1k", |b| {
    b.iter(|| {
      let mut fitted = TMultivariate::default();
      fitted.fit(data.view()).unwrap()
    })
  });
  let nac_data = pseudo_observations(
    nac_d4()
      .sample(2_000, &Deterministic::new(1))
      .unwrap()
      .view(),
  );
  group.bench_function("nac_fit_d4_n2k", |b| {
    b.iter(|| {
      let mut fitted = NestedArchimedean::unfitted(BivariateFamily::Gumbel).unwrap();
      fitted.fit(nac_data.view()).unwrap()
    })
  });
  group.finish();
}

fn gof(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/gof");
  group.sample_size(10);
  let clayton = Clayton::new(2.0);
  let pairs = pseudo_observations(clayton.sample(300, &Deterministic::new(1)).unwrap().view());
  let mut fitted = Clayton::default();
  fitted.fit(pairs.view()).unwrap();
  group.bench_function("clayton_cvm_n300_r10", |b| {
    b.iter(|| {
      gof_cramer_von_mises(
        &fitted,
        pairs.view(),
        GofConfig {
          replications: 10,
          alpha: 0.05,
        },
        &Deterministic::new(100),
        |c, x| c.fit(x),
      )
      .unwrap()
    })
  });
  group.finish();
}

fn bench_ranks_and_refits(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/ranks_and_refits");
  let mut normal = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(42));
  for (n, d) in [(257, 2), (2048, 32)] {
    let raw = normal.sample_matrix(n, d);
    group.bench_function(format!("ranks_{n}x{d}"), |b| {
      b.iter(|| pseudo_observations(black_box(raw.view())))
    });
  }
  let clayton = Clayton::new(1.7);
  let sample = pseudo_observations(clayton.sample(600, &Deterministic::new(17)).unwrap().view());
  let cfg = GofConfig {
    replications: 17,
    alpha: 0.05,
  };
  group.bench_function("serial_600x17", |b| {
    b.iter(|| {
      gof_cramer_von_mises(
        &clayton,
        black_box(sample.view()),
        cfg,
        &Deterministic::new(23),
        |m, x| m.fit(x),
      )
      .unwrap()
    })
  });
  group.bench_function("parallel_600x17", |b| {
    b.iter(|| {
      gof_cramer_von_mises_parallel(&clayton, black_box(sample.view()), cfg, 23, |m, x| m.fit(x))
        .unwrap()
    })
  });
  group.bench_function("bb1_fit_600", |b| {
    b.iter(|| {
      let mut fitted = Bb1::default();
      fitted.fit(black_box(sample.view())).unwrap();
      fitted
    })
  });
  group.finish();
}

fn empirical_cdf(c: &mut Criterion) {
  let mut group = c.benchmark_group("copulas/empirical_cdf");
  group.warm_up_time(Duration::from_millis(500));
  group.measurement_time(Duration::from_secs(3));
  group.sample_size(15);
  for (n, q) in [(32, 8), (257, 257), (4096, 1), (4096, 64), (4096, 4096)] {
    let mut normal = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(42));
    let data = normal.sample_matrix(n, 2);
    let model = EmpiricalCopula2D::new(data.column(0), data.column(1)).unwrap();
    let queries = pseudo_observations(normal.sample_matrix(q, 2).view());
    group.bench_function(format!("{n}x{q}"), |b| {
      b.iter(|| model.cdf(black_box(queries.view())).unwrap())
    });
  }
  group.finish();
}

criterion_group!(
  benches,
  empirical_cdf,
  bench_ranks_and_refits,
  bivariate_sample,
  multivariate_sample,
  student_sampling,
  bivariate_cdf,
  multivariate_cdf,
  multivariate_pdf,
  fit,
  gof
);
criterion_main!(benches);
