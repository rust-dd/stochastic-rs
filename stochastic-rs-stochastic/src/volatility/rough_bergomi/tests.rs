use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

fn model(hurst: f64, n: usize, seed: u64) -> RoughBergomi<f64, Deterministic> {
  RoughBergomi::new(
    hurst,
    0.4,
    0.2,
    100.0,
    0.0,
    -0.6,
    n,
    Some(1.0),
    Deterministic::new(seed),
  )
}

/// Bennedsen–Lunde–Pakkanen (2017) Proposition 2.8: the `k = 2` weight is
/// `Δ^α (2^{α+1} − 1)/(α+1)`; at `H = ½` every weight is one and the exact integral the increment.
#[test]
fn hybrid_weights_match_the_closed_forms() {
  let (kernel, on_increment, residual_sd) =
    RoughBergomiSampler::<f64, Deterministic>::hybrid_weights(0.1, 0.01, 6);
  let alpha = -0.4;
  let expected_k2 = 0.01_f64.powf(alpha) * (2.0_f64.powf(alpha + 1.0) - 1.0) / (alpha + 1.0);
  assert!((kernel[2] - expected_k2).abs() < 1e-12);
  assert!((on_increment - 0.01_f64.powf(alpha) / (alpha + 1.0)).abs() < 1e-12);
  let expected_var =
    0.01_f64.powf(2.0 * alpha + 1.0) * (1.0 / (2.0 * alpha + 1.0) - 1.0 / (alpha + 1.0).powi(2));
  assert!((residual_sd * residual_sd - expected_var).abs() < 1e-14);
  assert!(
    kernel[2] > kernel[3] && kernel[3] > kernel[4],
    "weights decay"
  );
  let (brownian, on_inc, sd) =
    RoughBergomiSampler::<f64, Deterministic>::hybrid_weights(0.5, 0.01, 6);
  assert!(brownian[2..].iter().all(|w| (w - 1.0).abs() < 1e-12));
  assert!((on_inc - 1.0).abs() < 1e-12 && sd.abs() < 1e-9);
}

#[test]
fn the_hybrid_weights_keep_their_digits_in_single_precision() {
  let (w, _, _) = RoughBergomiSampler::<f32, Unseeded>::hybrid_weights(0.1, 1.0 / 4096.0, 4001);
  let exact = [
    (2usize, 23.944_391_87_f64),
    (100, 4.424_006_643),
    (1000, 1.758_048_573),
    (4000, 1.009_582_234),
  ];
  for (k, e) in exact {
    assert!(
      (w[k] as f64 / e - 1.0).abs() < 1e-6,
      "k = {k}: got {}, exact {e}",
      w[k]
    );
  }
}

/// `E[v_t] = v_0²` for every `t`, since the `½ν²t^{2H}` compensator is exact when
/// `Var[W^H_t] = t^{2H}`, and the sample variance of the implied `W^H_t` tracks `t^{2H}`.
#[test]
fn variance_driver_is_a_martingale_with_t_2h_variance() {
  let n = 65;
  let paths = 20_000;
  let m = model(0.1, n, 7);
  let v2 = m
    .sample_par(paths)
    .iter()
    .map(|[_, v2]| v2.clone())
    .collect::<Vec<_>>();
  let nu = 0.4;
  for i in [8usize, 32, 64] {
    let t = i as f64 / 64.0;
    let mean: f64 = v2.iter().map(|p| p[i]).sum::<f64>() / paths as f64 / 0.04;
    assert!((mean - 1.0).abs() < 0.04, "t {t}: E[v]/v0² = {mean}");
    let logs: Vec<f64> = v2
      .iter()
      .map(|p| ((p[i] / 0.04).ln() + 0.5 * nu * nu * t.powf(0.2)) / nu)
      .collect();
    let mean_w = logs.iter().sum::<f64>() / paths as f64;
    let var_w = logs.iter().map(|w| (w - mean_w).powi(2)).sum::<f64>() / paths as f64;
    assert!(
      (var_w / t.powf(0.2) - 1.0).abs() < 0.05,
      "t {t}: Var[W^H] = {var_w}, t^2H = {}",
      t.powf(0.2)
    );
  }
}

/// The lag-one autocorrelation of the log-variance increments is fGN's `½(2^{2H} − 2)` at
/// `H = 0.1`, a negative number independent increments cannot produce.
#[test]
fn log_variance_increments_are_antipersistent() {
  let n = 257;
  let paths = 4_000;
  let m = model(0.1, n, 3);
  let (mut num, mut den) = (0.0, 0.0);
  for [_, v2] in m.sample_par(paths) {
    let w: Vec<f64> = v2.iter().map(|v| (v / 0.04).ln()).collect();
    let d: Vec<f64> = w.windows(2).map(|p| p[1] - p[0]).collect();
    for k in 128..d.len() - 1 {
      num += d[k] * d[k + 1];
      den += d[k] * d[k];
    }
  }
  let rho1 = num / den;
  let fgn = 0.5 * (2.0_f64.powf(0.2) - 2.0);
  assert!(
    rho1 < -0.3 && (rho1 - fgn).abs() < 0.08,
    "rho1 {rho1} vs fGN {fgn}"
  );
}

/// Scalar κ = 1 recurrence used before batching by lag, including the original draw order.
fn scalar_path<T: FloatExt>(
  m: &RoughBergomi<T, Deterministic>,
  seed: &Deterministic,
) -> [Array1<T>; 2] {
  let dt = m.cgns.dt();
  let (weights, on_increment, residual) =
    RoughBergomiSampler::<T, Deterministic>::hybrid_weights(m.hurst, dt, m.n);
  let [x, z] = m.cgns.sample_impl(seed);
  let mut eps = Array1::zeros(m.n - 1);
  stochastic_rs_distributions::normal::SimdNormal::<T>::new(T::zero(), T::one())
    .seeded(seed)
    .fill_slice(eps.as_slice_mut().unwrap());
  let two_h = T::from_usize_(2) * m.hurst;
  let mut s = Array1::from_elem(m.n, m.s0);
  let mut v = Array1::from_elem(m.n, m.v0.powi(2));
  for i in 1..m.n {
    s[i] = s[i - 1] + m.r * s[i - 1] * dt + v[i - 1].sqrt() * s[i - 1] * x[i - 1];
    let mut driver = on_increment * z[i - 1] + residual * eps[i - 1];
    for k in 2..=i {
      driver += weights[k] * z[i - k];
    }
    let time = T::from_usize_(i) * dt;
    v[i] = v[0]
      * (m.nu * two_h.sqrt() * driver - T::from_f64_fast(0.5) * m.nu.powi(2) * time.powf(two_h))
        .exp();
  }
  [s, v]
}

fn check_history<T: FloatExt>() {
  let f = T::from_f64_fast;
  for (n, h) in [
    (2, 0.1),
    (3, 0.5),
    (18, 0.35),
    (65, 0.05),
    (258, 0.5),
    (1025, 0.1),
    (1031, 0.2),
  ] {
    let m = RoughBergomi::new(
      f(h),
      f(0.7),
      f(0.2),
      f(100.0),
      f(0.03),
      f(-0.75),
      n,
      Some(f(1.7)),
      Deterministic::new(72),
    );
    let seed = m.seed.clone().derive();
    let mut direct = m.clone().sampler();
    let mut fft = m.clone().with_fft_history(true).sampler();
    let mut path = std::array::from_fn(|_| Array1::zeros(n));
    for _ in 0..3 {
      let reference = scalar_path(&m, &seed);
      for row in &mut path {
        row.fill(T::nan());
      }
      direct.sample_into(&mut path);
      let accelerated = fft.sample();
      for row in 0..2 {
        // Allow roundoff from the history sum and the subsequent Euler steps.
        let scale = if row == 0 { m.s0 } else { m.v0.powi(2) };
        let tol = f(4.0) * T::machine_epsilon() * T::from_usize_(n).sqrt();
        for i in 0..n {
          let expected = reference[row][i];
          assert_eq!(
            path[row][i].to_f64().unwrap().to_bits(),
            expected.to_f64().unwrap().to_bits()
          );
          let actual = accelerated[row][i];
          assert!(
            (actual - expected).abs() <= tol * scale.max(expected.abs()),
            "n={n} H={h} row={row} i={i} actual={actual:?} expected={expected:?}"
          );
        }
        assert_eq!(accelerated[row][1], reference[row][1]);
      }
    }
  }
}

#[test]
fn history_matches_scalar_paths_in_both_precisions() {
  check_history::<f32>();
  check_history::<f64>();
}

#[test]
fn history_replays_across_chunks_and_thread_counts() {
  for fft in [false, true] {
    let fresh = || model(0.1, 259, 11).with_fft_history(fft);
    let pool = |n| {
      rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
    };
    let a = fresh();
    let b = fresh();
    assert!(a.sample_par(0).is_empty());
    let paths = pool(1).install(|| a.try_sample_par(131).unwrap());
    let mapped = pool(4).install(|| b.sample_map(131, Clone::clone));
    assert_eq!(paths, mapped);
    assert_eq!(a.sample(), b.try_sample().unwrap());
    let changed = model(0.3, 15, 11)
      .with_fft_history(fft)
      .with_hurst(0.1)
      .with_points(259);
    assert_eq!(changed.sample(), fresh().sample());
  }
}
