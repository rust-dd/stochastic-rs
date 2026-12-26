//! Bulk transforms must keep the same input draws and leave the stream at the same position.

use ndarray::Array2;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SimdRng;
use stochastic_rs_core::simd_rng::SimdRngExt;
#[cfg(feature = "unstable-dual-stream-rng")]
use stochastic_rs_core::simd_rng_dual::SimdRngDual;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::SimdFloatExt;
use stochastic_rs_distributions::SimdKernel;
use stochastic_rs_distributions::chi_square::SimdChiSquared;
use stochastic_rs_distributions::lognormal::SimdLogNormal;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::pareto::SimdPareto;
use stochastic_rs_distributions::weibull::SimdWeibull;
use stochastic_rs_distributions::wishart::SimdWishart;

fn compare<T: SimdFloatExt, R: SimdRngExt, D: SimdKernel<Item = T>>(law: D) {
  let mut bulk = Seeded::<D, R>::new(law, &Deterministic::new(42));
  let mut portable = bulk.clone();
  for len in [255, 256, 257, 264, 511, 512, 1_003, 4_096] {
    let xs = bulk.sample_n(len);
    // Multiples of 64 preserve the parent kernels' tails, including Pareto's short-fill rule.
    let mut start = 0;
    while start < len {
      let n = if len - start >= 256 { 128 } else { len - start };
      let expected = portable.sample_n(n);
      for (i, &y) in expected.iter().enumerate() {
        let x = xs[start + i];
        let tol = T::from_f64_fast(32.0) * T::machine_epsilon() * y.abs();
        assert!(
          (x - y).abs() <= tol,
          "n={len} at {}: {x:?} vs {y:?}",
          start + i
        );
      }
      start += n;
    }
    assert_eq!(bulk.sample_n(37), portable.sample_n(37));
  }
}

fn transforms<T: SimdFloatExt, R: SimdRngExt>() {
  let f = T::from_f64_fast;
  compare::<T, R, _>(SimdLogNormal::new(f(-0.3), f(1.2)));
  compare::<T, R, _>(SimdPareto::new(f(1.7), f(1.3)));
  compare::<T, R, _>(SimdWeibull::new(f(2.1), f(1.5)));
}

#[test]
fn bulk_matches_short_fills() {
  transforms::<f32, SimdRng>();
  transforms::<f64, SimdRng>();
}

#[cfg(feature = "unstable-dual-stream-rng")]
#[test]
fn dual_stream_matches_short_fills() {
  transforms::<f32, SimdRngDual>();
  transforms::<f64, SimdRngDual>();
}

fn wishart<T: SimdFloatExt>(p: usize) {
  let l = Array2::from_shape_fn((p, p), |(i, j)| match i.checked_sub(j) {
    Some(0) => T::from_f64_fast(1.25),
    // Dyadic entries keep L exactly recoverable while exercising every panel.
    Some(_) => T::from_f64_fast((((i * 13 + j * 7) % 17) as f64 - 8.0) / 128.0),
    None => T::zero(),
  });
  let nu = T::from_usize_(p + 8);
  let law = SimdWishart::new(nu, l.dot(&l.t()));
  let mut stream = law.seeded(&Deterministic::new(42));
  let mut replay = stream.clone();
  let sample = stream.sample();
  assert_eq!(sample, replay.sample());
  assert_eq!(stream.sample(), replay.sample());
  let seed = Deterministic::new(42);
  let mut a = Array2::<T>::zeros((p, p));
  for j in 0..p {
    let chi = SimdChiSquared::new(nu - T::from_usize_(j));
    a[[j, j]] = chi.seeded(&seed).sample().sqrt();
  }
  let mut normal = SimdNormal::<T>::default().seeded(&seed);
  for j in 0..p {
    for i in j + 1..p {
      a[[i, j]] = normal.sample();
    }
  }
  let m = l.dot(&a);
  let expected = m.dot(&m.t());
  for ((i, j), &x) in sample.indexed_iter() {
    let scale = (expected[[i, i]] * expected[[j, j]]).sqrt();
    let tol = T::from_usize_(4 * p) * T::machine_epsilon() * scale;
    assert!((x - expected[[i, j]]).abs() <= tol, "p={p} at ({i}, {j})");
  }
}

#[test]
fn wishart_matches_bartlett_at_tile_boundaries() {
  // 72 (f64) and 80 (f32) exercise the narrower kernel even on AVX-512 hosts.
  for p in [63, 64, 65, 72, 80, 96, 128] {
    wishart::<f32>(p);
    wishart::<f64>(p);
  }
}
