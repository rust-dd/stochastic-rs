use std::convert::Infallible;
use std::hint::black_box;
use std::time::Duration;

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use ndarray::Array1;
use rand::Rng;
use rand::TryRng;
use rand::distr::Distribution;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::alpha_stable::SimdAlphaStable;
use stochastic_rs::distributions::generalized_inverse_gauss::SimdGig;
use stochastic_rs::distributions::inverse_gauss::SimdInverseGauss;
use stochastic_rs::distributions::normal_inverse_gauss::SimdNormalInverseGauss;
use stochastic_rs::distributions::skew_t::SimdSkewT;
use stochastic_rs::distributions::tempered_stable::SimdTemperedStable;
use stochastic_rs::simd_rng::SimdRng;
use stochastic_rs::simd_rng::Unseeded;

use super::SIZES;

/// The buffered stream, the scalar draw and a bulk fill, plus `rand_distr`'s law on the same
/// `SimdRng` for inverse Gaussian and NIG; it has no stable, tempered-stable, GIG or skew-t law.
macro_rules! bench_heavy_tailed {
  ($fn_name:ident, $group_name:expr, $law:expr $(, $rand:expr)?) => {
    pub fn $fn_name(c: &mut Criterion) {
      let mut group = c.benchmark_group($group_name);
      group.measurement_time(Duration::from_secs(3));
      group.warm_up_time(Duration::from_millis(500));

      for &(label, n) in SIZES {
        group.bench_with_input(BenchmarkId::new("seeded/f64", label), &n, |b, &n| {
          let mut dist = $law.seeded(&Unseeded);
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
          let dist = $law;
          b.iter(|| {
            let mut s = 0.0f64;
            for _ in 0..n {
              s += dist.sample(&mut rng);
            }
            black_box(s)
          });
        });
        group.bench_with_input(BenchmarkId::new("fill_slice/f64", label), &n, |b, &n| {
          let mut dist = $law.seeded(&Unseeded);
          let mut out = vec![0.0f64; n];
          b.iter(|| {
            dist.fill_slice(&mut out);
            black_box(out[n - 1])
          });
        });
        $(
          group.bench_with_input(BenchmarkId::new("rand_distr/f64", label), &n, |b, &n| {
            let mut rng = SimdRng::from_seed(7);
            let dist = $rand;
            b.iter(|| {
              let mut s = 0.0f64;
              for _ in 0..n {
                s += dist.sample(&mut rng);
              }
              black_box(s)
            });
          });
        )?
      }

      group.finish();
    }
  };
}

bench_heavy_tailed!(
  bench_alpha_stable,
  "AlphaStable",
  SimdAlphaStable::<f64>::new(1.7, 0.3, 1.0, 0.0)
);

bench_heavy_tailed!(
  bench_nig,
  "NIG",
  SimdNormalInverseGauss::<f64>::new(2.0, 0.5, 1.0, 0.1),
  rand_distr::NormalInverseGaussian::<f64>::new(2.0, 0.5).unwrap()
);

bench_heavy_tailed!(
  bench_inverse_gauss,
  "InverseGauss",
  SimdInverseGauss::<f64>::new(1.5, 3.0),
  rand_distr::InverseGaussian::<f64>::new(1.5, 3.0).unwrap()
);

bench_heavy_tailed!(bench_gig, "GIG", SimdGig::<f64>::new(0.3, 2.0, 0.5));

bench_heavy_tailed!(
  bench_tempered_stable,
  "TemperedStable",
  SimdTemperedStable::<f64>::new(0.6, 2.0, 1.5)
);

bench_heavy_tailed!(bench_skew_t, "SkewT", SimdSkewT::<f64>::new(5.0, -0.3));

// SimdRng's scalar u32 draws are the low half of the same word stream.
struct Words<F>(F);

impl<F: FnMut() -> u64> TryRng for Words<F> {
  type Error = Infallible;

  fn try_next_u64(&mut self) -> Result<u64, Infallible> {
    Ok((self.0)())
  }

  fn try_next_u32(&mut self) -> Result<u32, Infallible> {
    Ok((self.0)() as u32)
  }

  fn try_fill_bytes(&mut self, out: &mut [u8]) -> Result<(), Infallible> {
    for chunk in out.chunks_mut(8) {
      chunk.copy_from_slice(&(self.0)().to_le_bytes()[..chunk.len()]);
    }
    Ok(())
  }
}

fn batch(law: &impl Distribution<f64>, rng: &mut impl Rng, n: usize) -> f64 {
  (0..n).map(|_| law.sample(rng)).sum()
}

fn stable_cost(c: &mut Criterion, name: &str, law: impl Distribution<f64>) {
  const N: usize = 2048;

  // Count every rejected proposal too, then replay exactly that sequence without generating words.
  let start = SimdRng::from_seed(7);
  let mut rng = start.clone();
  let mut count = 0;
  let mut counter = Words(|| {
    count += 1;
    rng.next_u64()
  });
  let expected = batch(&law, &mut counter, N);
  let mut rng = start.clone();
  let tape = Array1::from_shape_simple_fn(count, || rng.next_u64());
  let replay = || {
    let mut words = tape.iter();
    let result = batch(&law, &mut Words(|| *words.next().unwrap()), N);
    assert_eq!(words.len(), 0);
    result
  };
  assert_eq!(replay().to_bits(), expected.to_bits());
  assert_eq!(
    batch(&law, &mut start.clone(), N).to_bits(),
    expected.to_bits()
  );

  let mut group = c.benchmark_group(format!("Stable/cost/{name}"));
  group
    .throughput(Throughput::Elements(N as u64))
    .sample_size(15)
    .warm_up_time(Duration::from_millis(100))
    .measurement_time(Duration::from_millis(400));
  group.bench_function("rng", |b| {
    b.iter_batched(
      || start.clone(),
      |mut rng| (0..count).fold(0_u64, |sum, _| sum.wrapping_add(rng.next_u64())),
      BatchSize::SmallInput,
    )
  });
  group.bench_function("transform", |b| b.iter(replay));
  group.bench_function("sample", |b| {
    b.iter_batched(
      || start.clone(),
      |mut rng| batch(&law, &mut rng, N),
      BatchSize::SmallInput,
    )
  });
  group.finish();
}

pub fn bench_stable_costs(c: &mut Criterion) {
  for alpha in [0.99999, 1.0, 1.00001, 1.7] {
    stable_cost(
      c,
      &format!("alpha_{alpha}"),
      SimdAlphaStable::new(alpha, 0.5, 1.0, 0.0),
    );
  }
  for alpha in [0.6, 0.99, 0.9999] {
    stable_cost(
      c,
      &format!("tempered_{alpha}"),
      SimdTemperedStable::new(alpha, 2.0, 1.0),
    );
  }
}
