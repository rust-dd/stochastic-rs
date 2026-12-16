//! Risk-metrics benches: Gaussian / historical VaR, ES and max drawdown on 100k observations,
//! bucket DV01 on a 10-pillar curve, and a stress-test engine over 8 curve / spot scenarios.

use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use ndarray::Array1;
use ndarray::array;
use rand_distr::Distribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::quant::curves::DiscountCurve;
use stochastic_rs::quant::curves::InterpolationMethod;
use stochastic_rs::quant::portfolio::momentum::AssetModelEstimate;
use stochastic_rs::quant::portfolio::momentum::WeightScheme;
use stochastic_rs::quant::portfolio::momentum::build_portfolio;
use stochastic_rs::quant::portfolio::momentum::build_portfolio_target;
use stochastic_rs::quant::portfolio::momentum::compute_scores;
use stochastic_rs::quant::portfolio::optimizers::OptimizerConfig;
use stochastic_rs::quant::portfolio::optimizers::optimize_with_method;
use stochastic_rs::quant::portfolio::types::OptimizerMethod;
use stochastic_rs::quant::risk::CurveShift;
use stochastic_rs::quant::risk::Scenario;
use stochastic_rs::quant::risk::Shock;
use stochastic_rs::quant::risk::StressTest;
use stochastic_rs::quant::risk::VarMethod;
use stochastic_rs::quant::risk::bucket_dv01;
use stochastic_rs::quant::risk::gaussian_es;
use stochastic_rs::quant::risk::gaussian_var;
use stochastic_rs::quant::risk::historical_var;
use stochastic_rs::quant::risk::max_drawdown;
use stochastic_rs::quant::risk::var::PnlOrLoss;
use stochastic_rs::quant::risk::var_es_levels;
use stochastic_rs::quant::risk::xva::ExposureProfile;
use stochastic_rs::quant::risk::xva::irs::HullWhiteSwapExposure;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::SimdRng;

fn pnl_samples(n: usize, mean: f64, sigma: f64) -> Array1<f64> {
  let mut s: u64 = 0xDEAD_BEEF;
  let mut step = || {
    s = s
      .wrapping_mul(6_364_136_223_846_793_005)
      .wrapping_add(1_442_695_040_888_963_407);
    (s >> 33) as u32 as f64 / u32::MAX as f64
  };
  let mut out = Array1::zeros(n);
  let mut i = 0;
  while i + 1 < n {
    let u1 = step().max(1e-12);
    let u2 = step();
    let r = (-2.0 * u1.ln()).sqrt();
    let t = 2.0 * std::f64::consts::PI * u2;
    out[i] = mean + sigma * r * t.cos();
    out[i + 1] = mean + sigma * r * t.sin();
    i += 2;
  }
  out
}

fn equity_from(returns: &Array1<f64>) -> Array1<f64> {
  let mut out = Array1::zeros(returns.len() + 1);
  out[0] = 100.0;
  for (i, &r) in returns.iter().enumerate() {
    out[i + 1] = out[i] * (1.0 + r);
  }
  out
}

fn bench_var(c: &mut Criterion) {
  let pnl = pnl_samples(100_000, 0.0002, 0.01);

  c.bench_function("risk_gaussian_var_100k", |b| {
    b.iter(|| std::hint::black_box(gaussian_var(pnl.view(), 0.99, PnlOrLoss::Pnl).unwrap()));
  });

  c.bench_function("risk_historical_var_100k", |b| {
    b.iter(|| std::hint::black_box(historical_var(pnl.view(), 0.99, PnlOrLoss::Pnl).unwrap()));
  });
}

fn bench_es(c: &mut Criterion) {
  let pnl = pnl_samples(100_000, 0.0002, 0.01);

  c.bench_function("risk_gaussian_es_100k", |b| {
    b.iter(|| std::hint::black_box(gaussian_es(pnl.view(), 0.975, PnlOrLoss::Pnl).unwrap()));
  });
}

fn bench_var_es_levels(c: &mut Criterion) {
  let levels = array![0.975, 0.9, 0.99, 0.95, 0.999];
  let mut group = c.benchmark_group("risk/var_es_levels");
  for n in [1_001, 100_000] {
    let pnl = pnl_samples(n, 0.0002, 0.01);
    for method in [VarMethod::Historical, VarMethod::Gaussian] {
      group.bench_function(BenchmarkId::new(method.to_string(), n), |b| {
        b.iter(|| var_es_levels(pnl.view(), levels.view(), PnlOrLoss::Pnl, method).unwrap())
      });
    }
  }
  group.finish();
}

fn bench_drawdown(c: &mut Criterion) {
  let pnl = pnl_samples(100_000, 0.0002, 0.01);
  let equity = equity_from(&pnl);

  c.bench_function("risk_max_drawdown_100k", |b| {
    b.iter(|| std::hint::black_box(max_drawdown(equity.view())));
  });
}

fn bench_bucket_dv01(c: &mut Criterion) {
  let times = array![0.25_f64, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0];
  let rates = array![
    0.03_f64, 0.03, 0.03, 0.035, 0.035, 0.04, 0.04, 0.04, 0.045, 0.045
  ];
  let curve = DiscountCurve::from_zero_rates(
    times.view(),
    rates.view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );

  c.bench_function("risk_bucket_dv01_10_pillars_portfolio_of_6_zcb", |b| {
    b.iter(|| {
      let sens = bucket_dv01(&curve, 1e-4, |c| {
        c.discount_factor(1.0)
          + c.discount_factor(3.0)
          + c.discount_factor(5.0)
          + c.discount_factor(7.0)
          + c.discount_factor(10.0)
          + c.discount_factor(30.0)
      });
      std::hint::black_box(sens.parallel_dv01)
    });
  });
}

fn bench_stress_test(c: &mut Criterion) {
  let times = array![1.0_f64, 3.0, 5.0, 10.0];
  let rates = array![0.03_f64, 0.03, 0.03, 0.03];
  let base_curve = DiscountCurve::from_zero_rates(
    times.view(),
    rates.view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );

  let scenarios = vec![
    Scenario::new("+100bp").with_curve_shift("discount", CurveShift::Parallel(0.01)),
    Scenario::new("-100bp").with_curve_shift("discount", CurveShift::Parallel(-0.01)),
    Scenario::new("steepen").with_curve_shift(
      "discount",
      CurveShift::Twist {
        short_shift: -0.005,
        long_shift: 0.015,
      },
    ),
    Scenario::new("flatten").with_curve_shift(
      "discount",
      CurveShift::Twist {
        short_shift: 0.01,
        long_shift: -0.005,
      },
    ),
    Scenario::new("5Y kink").with_curve_shift(
      "discount",
      CurveShift::KeyRate {
        pillar: 5.0,
        amount: 0.01,
      },
    ),
    Scenario::new("10Y kink").with_curve_shift(
      "discount",
      CurveShift::KeyRate {
        pillar: 10.0,
        amount: 0.005,
      },
    ),
    Scenario::new("spot -20%").with_shock("spot", Shock::Multiplicative(0.8)),
    Scenario::new("spot +20%").with_shock("spot", Shock::Multiplicative(1.2)),
  ];

  let stress = StressTest::new(scenarios);
  let equity = 100.0_f64;

  c.bench_function("risk_stress_test_8_scenarios", |b| {
    b.iter(|| {
      let results = stress.run(
        || base_curve.discount_factor(5.0) * equity,
        |s| {
          let c = s.resolve_curve("discount", &base_curve);
          let x = s.resolve_scalar("spot", equity);
          c.discount_factor(5.0) * x
        },
      );
      std::hint::black_box(results.len())
    });
  });
}

fn bench_xva(c: &mut Criterion) {
  let mut group = c.benchmark_group("risk/xva");
  group.sample_size(10);
  group.warm_up_time(Duration::from_millis(500));
  group.measurement_time(Duration::from_secs(3));
  let curve = DiscountCurve::from_zero_rates(
    array![0.25, 1.0, 3.0, 5.0, 10.0, 20.0].view(),
    array![0.02, 0.023, 0.025, 0.03, 0.035, 0.033].view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  for (paths, dates) in [(64, 8), (1_024, 40)] {
    let times = (1..=dates).map(|i| i as f64 * 0.5).collect();
    let swap = HullWhiteSwapExposure::new(0.1, 0.01, 1e6, 0.03, times, 0.5).with_steps_per_year(12);
    let seed = Deterministic::new(42);
    group.bench_function(BenchmarkId::new("mtm", format!("{paths}x{dates}")), |b| {
      b.iter(|| swap.mtm_matrix(&curve, paths, &seed))
    });
  }
  for paths in [256, 16_384] {
    let times = (1..=12).map(|i| i as f64 * 0.5).collect::<Vec<_>>();
    let mtm = pnl_samples(paths * 12, 0.0, 0.01)
      .into_shape_with_order((paths, 12))
      .unwrap();
    group.bench_function(BenchmarkId::new("profile", paths), |b| {
      b.iter(|| ExposureProfile::from_mtm(mtm.view(), times.clone(), 0.95))
    });
  }
  group.finish();
}

fn bench_portfolio(c: &mut Criterion) {
  let mu = [0.03, 0.07, 0.05, 0.08, 0.12, 0.10];
  let vols = [0.09, 0.15, 0.10, 0.12, 0.21, 0.18];
  let cov: Vec<Vec<_>> = vols
    .iter()
    .enumerate()
    .map(|(i, v)| {
      vols
        .iter()
        .enumerate()
        .map(|(j, w)| v * w * if i == j { 1.0 } else { 0.25 })
        .collect()
    })
    .collect();

  // Shared and independent shocks give the same 0.25 pairwise correlation as the covariance input.
  let mut rng = SimdRng::from_seed(42);
  let normal = SimdNormal::<f64>::new(0.0, 1.0);
  let common = std::array::from_fn::<_, 252, _>(|_| normal.sample(&mut rng));
  let returns: Vec<Vec<_>> = mu
    .iter()
    .zip(vols)
    .map(|(mean, vol)| {
      common
        .iter()
        .map(|shock| {
          let z = 0.5 * shock + 0.75_f64.sqrt() * normal.sample(&mut rng);
          mean / 252.0 + vol * z / 252.0_f64.sqrt()
        })
        .collect()
    })
    .collect();
  let config = OptimizerConfig::default();
  let mut group = c.benchmark_group("portfolio");
  group.sample_size(20);
  for (name, method, short) in [
    ("markowitz", OptimizerMethod::Markowitz, false),
    ("markowitz_long_short", OptimizerMethod::Markowitz, true),
    ("mean_cvar", OptimizerMethod::MeanCvar, false),
    ("mean_cvar_long_short", OptimizerMethod::MeanCvar, true),
    ("inverse_vol", OptimizerMethod::InverseVol, false),
    ("risk_parity", OptimizerMethod::RiskParity, false),
    ("hrp", OptimizerMethod::Hrp, false),
    ("black_litterman", OptimizerMethod::BlackLitterman, false),
  ] {
    group.bench_function(name, |b| {
      let solve = || {
        optimize_with_method(
          method,
          &mu,
          &cov,
          None,
          Some(&returns),
          0.08,
          0.02,
          0.05,
          short,
          &config,
        )
      };
      let result = solve();
      assert_eq!(result.weights.len(), mu.len());
      assert!(result.volatility > 0.0 && result.expected_return.is_finite());
      b.iter(solve)
    });
  }

  let assets: Vec<_> = mu
    .iter()
    .zip(vols)
    .enumerate()
    .map(|(i, (&mean, vol))| {
      AssetModelEstimate::new(format!("asset-{i}"), mean, vol, "gbm", 252, 0.1)
    })
    .collect();
  let scores = compute_scores(&assets, 0.02);
  group.bench_function("momentum_target", |b| {
    let solve =
      || build_portfolio_target(&scores, 0.08, 0.02, &returns, OptimizerMethod::Markowitz);
    assert!(!solve().long_positions.is_empty());
    b.iter(solve)
  });
  group.bench_function("momentum_rank", |b| {
    let rank = || build_portfolio(&scores, 2, 2, WeightScheme::ScoreWeighted, None);
    let result = rank();
    assert_eq!(
      (result.long_positions.len(), result.short_positions.len()),
      (2, 2)
    );
    b.iter(rank)
  });
  group.finish();
}

criterion_group!(
  benches,
  bench_xva,
  bench_var,
  bench_es,
  bench_var_es_levels,
  bench_drawdown,
  bench_bucket_dv01,
  bench_stress_test,
  bench_portfolio
);
criterion_main!(benches);
