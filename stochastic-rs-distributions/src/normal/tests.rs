use ndarray::ArrayView1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SimdRng;
use stochastic_rs_stats::goodness_of_fit::kolmogorov_smirnov::KolmogorovSmirnovConfig;
use stochastic_rs_stats::goodness_of_fit::kolmogorov_smirnov::kolmogorov_smirnov_test;
use wide::i32x8;

use super::SimdNormal;
use super::ZigFill;
use super::nfix;
use super::zig_batch8;
use super::zig_tables;
use crate::SimdFloatExt;
use crate::tests::scalar_ks_best_p;
use crate::traits::DistributionExt as _;
use crate::traits::DistributionSampler;
use crate::traits::SimdDistribution;
use crate::traits::SimdKernel;

const SEEDS: [u64; 3] = [2718, 999, 42];

fn check_rejection_order<T: SimdFloatExt>() {
  let tables = zig_tables();
  let mu = T::from_f64_fast(-0.3);
  let sigma = T::from_f64_fast(1.7);
  let fill = ZigFill {
    tables,
    mu,
    sigma,
    mu_simd: T::splat(mu),
    sigma_simd: T::splat(sigma),
  };
  for mask in 0..=255 {
    let hz = std::array::from_fn(|i| {
      if mask & (1 << i) == 0 {
        12_345_678 + i as i32 * 128
      } else if i % 2 == 0 {
        i32::MIN
      } else {
        i32::MAX
      }
    });
    let mut actual = SimdRng::from_seed(73);
    let mut reference = actual.clone();
    let mut out = [T::nan(); 8];
    // SAFETY: zig_batch8 writes every lane and reads none.
    let dst = unsafe { stochastic_rs_core::simd_rng::as_uninit_mut(&mut out) };
    zig_batch8::<T, _, false>(i32x8::new(hz), &fill, &mut actual, dst.try_into().unwrap());
    for (i, h) in hz.into_iter().enumerate() {
      let layer = (h & 127) as usize;
      let z = if mask & (1 << i) != 0 {
        nfix::<T, _>(h, layer, tables, &mut reference)
      } else {
        T::from_f64_fast(h as f64) * T::from_f64_fast(tables.wn[layer])
      };
      assert_eq!(out[i], mu + sigma * z, "mask={mask}, lane={i}");
    }
    assert_eq!(actual.next_i32(), reference.next_i32());
    assert_eq!(actual.next_f64(), reference.next_f64());
  }
}

#[test]
fn rejected_lanes_consume_the_stream_from_left_to_right() {
  check_rejection_order::<f32>();
  check_rejection_order::<f64>();
}

fn mean(samples: &[f64]) -> f64 {
  samples.iter().sum::<f64>() / samples.len() as f64
}

/// KS at α = 0.05, best of three pinned seeds (`SEEDS`): one seed cannot be lucky on every
/// platform.
fn best_ks_p_value(
  n: usize,
  make_dist: impl Fn(u64) -> (Vec<f64>, Box<dyn Fn(f64) -> f64>),
) -> f64 {
  SEEDS
    .into_iter()
    .map(|seed| {
      let (samples, cdf) = make_dist(seed);
      assert_eq!(samples.len(), n);
      kolmogorov_smirnov_test(
        ArrayView1::from(&samples),
        cdf,
        KolmogorovSmirnovConfig::default(),
      )
      .unwrap()
      .p_value
      .unwrap()
    })
    .fold(0.0_f64, f64::max)
}

/// The dual-engine pair path interleaves batches from engines A and B —
/// every lane (including B's) must still be N(0, 1).
#[cfg(feature = "unstable-dual-stream-rng")]
#[test]
fn simd_normal_dual_pair_path_matches_theoretical_distribution() {
  const N: usize = 40_000;
  let best_p = best_ks_p_value(N, |seed| {
    let dist = SimdNormal::<f64>::new(0.0, 1.0);
    let mut stream = crate::Seeded::<_, stochastic_rs_core::simd_rng_dual::SimdRngDual>::new(
      dist,
      &Deterministic::new(seed),
    );
    let mut samples = vec![0.0_f64; N];
    stream.fill_slice(&mut samples);
    assert!(samples.iter().all(|x| x.is_finite()));
    (samples, Box::new(move |x| dist.cdf(x).unwrap()))
  });
  assert!(
    best_p > 0.01,
    "every seed gave p <= 0.01 (best {best_p}); likely a bug, not bad luck"
  );
}

#[test]
fn simd_normal_matches_theoretical_distribution() {
  const N: usize = 40_000;
  let mu = -0.75_f64;
  let sigma = 1.35_f64;

  let mut dist = SimdNormal::<f64>::new(mu, sigma).seeded(&Deterministic::new(0x4e07));
  let mut samples = vec![0.0_f64; N];
  dist.fill_slice(&mut samples);

  assert!(
    samples.iter().all(|x| x.is_finite()),
    "non-finite normal sample encountered"
  );

  let mean_emp = mean(&samples);
  let mean_se = sigma / (N as f64).sqrt();
  assert!(
    (mean_emp - mu).abs() < 6.0 * mean_se,
    "normal mean mismatch: emp={mean_emp}, target={mu}, se={mean_se}"
  );

  let best_p = best_ks_p_value(N, |seed| {
    let dist = SimdNormal::<f64>::new(mu, sigma);
    let mut samples = vec![0.0_f64; N];
    dist
      .seeded(&Deterministic::new(seed))
      .fill_slice(&mut samples);
    (samples, Box::new(move |x| dist.cdf(x).unwrap()))
  });
  assert!(
    best_p > 0.01,
    "every seed gave p <= 0.01 (best {best_p}); likely a bug, not bad luck"
  );
}

/// The ziggurat's tail, invisible to KS: `P(|z| > 4) = 6.3342e-5` (A&S 26.2.19), about 760 of 12e6
/// draws, held within five Poisson sd, where a tail folded inside the boundary gives 0.
#[test]
fn the_ziggurat_tail_reaches_past_its_boundary() {
  const CHUNK: usize = 1_000_000;
  const CHUNKS: usize = 4;
  const TAIL_PROBABILITY: f64 = 6.334_248_366_623_984e-5;
  let (mut counted, mut widest) = (0usize, 0.0_f64);
  for seed in SEEDS {
    let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed));
    let mut samples = vec![0.0_f64; CHUNK];
    for _ in 0..CHUNKS {
      dist.fill_slice(&mut samples);
      counted += samples.iter().filter(|z| z.abs() > 4.0).count();
      widest = samples.iter().fold(widest, |w, z| w.max(z.abs()));
    }
  }
  let drawn = (SEEDS.len() * CHUNKS * CHUNK) as f64;
  let expected = drawn * TAIL_PROBABILITY;
  let band = 5.0 * expected.sqrt();
  assert!(
    (counted as f64 - expected).abs() < band,
    "{counted} draws past four sigma in {drawn}, the law expects {expected:.0} ± {band:.0}"
  );
  assert!(
    widest > 4.5,
    "the widest of {drawn} draws was {widest}, so the tail is cut off"
  );
}

/// The moments the tail carries, kurtosis 3 and sixth moment 15, dominated by the rejection step's
/// draws; a tail folded inside the boundary gives 2.96 and 14.15.
#[test]
fn the_fourth_and_sixth_moments_match_the_normal() {
  const CHUNK: usize = 1_000_000;
  const CHUNKS: usize = 4;
  let (mut m2, mut m4, mut m6) = (0.0_f64, 0.0_f64, 0.0_f64);
  for seed in SEEDS {
    let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed));
    let mut samples = vec![0.0_f64; CHUNK];
    for _ in 0..CHUNKS {
      dist.fill_slice(&mut samples);
      m2 += samples.iter().map(|z| z * z).sum::<f64>();
      m4 += samples.iter().map(|z| z.powi(4)).sum::<f64>();
      m6 += samples.iter().map(|z| z.powi(6)).sum::<f64>();
    }
  }
  let drawn = (SEEDS.len() * CHUNKS * CHUNK) as f64;
  let (m2, m4, m6) = (m2 / drawn, m4 / drawn, m6 / drawn);
  // Var[z⁴] = E[z⁸] − E[z⁴]² = 105 − 9 and Var[z⁶] = 10395 − 225, so the
  // standard errors below are the law's own, not a chosen tolerance.
  let kurtosis_se = (96.0_f64 / drawn).sqrt();
  assert!(
    (m4 / (m2 * m2) - 3.0).abs() < 5.0 * kurtosis_se,
    "kurtosis {} against 3 ± {}",
    m4 / (m2 * m2),
    5.0 * kurtosis_se
  );
  let sixth_se = (10_170.0_f64 / drawn).sqrt();
  assert!(
    (m6 / m2.powi(3) - 15.0).abs() < 5.0 * sixth_se,
    "sixth moment {} against 15 ± {}",
    m6 / m2.powi(3),
    5.0 * sixth_se
  );
}

/// The honest `Distribution` draws from the caller's rng and agrees with the cdf.
#[test]
fn scalar_sample_matches_cdf() {
  let d = SimdNormal::<f64>::new(-0.75, 1.35);
  let best = scalar_ks_best_p(&d, |x| d.cdf(x).unwrap());
  assert!(best > 0.01, "best p = {best}");
}

/// A clone of a stream is a snapshot: both copies continue from the same position.
#[test]
fn seeded_clone_is_a_snapshot() {
  let mut s = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(3));
  for _ in 0..10 {
    s.sample();
  }
  let mut c = s.clone();
  for _ in 0..100 {
    assert_eq!(s.sample().to_bits(), c.sample().to_bits());
  }
}

#[test]
fn fill_with_is_deterministic_in_the_caller_rng() {
  let d = SimdNormal::<f64>::new(0.0, 1.0);
  let fill = |seed: u64| {
    let mut rng = SimdRng::from_seed(seed);
    let mut out = [0.0f64; 16];
    d.fill_with(&mut rng, &mut out);
    out.map(f64::to_bits)
  };
  assert_eq!(fill(5), fill(5));
  assert_ne!(fill(5), fill(6));
}

/// The getters read the arguments back; an inherent `mean()` must not hide `DistributionExt::mean`.
#[test]
fn getters_are_mu_and_sigma() {
  let n = SimdNormal::<f64>::new(0.5, 2.0);
  assert_eq!((n.mu(), n.sigma()), (0.5, 2.0));
  assert_eq!(n.mean(), Some(0.5));
}

/// The affine-free fill behind `FloatExt`'s thread-local stream equals a seeded `N(0, 1)` stream's
/// bulk fill.
#[test]
fn fill_standard_equals_the_standard_stream_fill() {
  for len in [7usize, 16, 1003] {
    let mut stream = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(21));
    let mut twin = stream.clone();
    let (mut a, mut b) = (vec![0.0f64; len], vec![0.0f64; len]);
    stream.fill_slice(&mut a);
    SimdNormal::<f64>::fill_standard(&mut twin.state_mut().rng, &mut b);
    assert!(
      a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
      "f64, len {len}"
    );
    let mut stream = SimdNormal::<f32>::new(0.0, 1.0).seeded(&Deterministic::new(21));
    let mut twin = stream.clone();
    let (mut a, mut b) = (vec![0.0f32; len], vec![0.0f32; len]);
    stream.fill_slice(&mut a);
    SimdNormal::<f32>::fill_standard(&mut twin.state_mut().rng, &mut b);
    assert!(
      a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
      "f32, len {len}"
    );
  }
}
