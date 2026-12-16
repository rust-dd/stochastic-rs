use std::hint::black_box;
use std::time::Duration;

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use ndarray::Array2;
use ndarray::array;
use ndarray::s;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::linalg;
use stochastic_rs::distributions::wishart::SimdWishart;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::Unseeded;

/// One Bartlett draw, including both matrix products.
pub fn bench_wishart(c: &mut Criterion) {
  let mut group = c.benchmark_group("Wishart");
  group.measurement_time(Duration::from_secs(3));
  group.warm_up_time(Duration::from_millis(500));
  let scale = array![[2.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.5]];
  group.bench_function("sample_f64", |b| {
    let mut stream = SimdWishart::<f64>::new(8.0, scale.clone()).seeded(&Unseeded);
    b.iter(|| black_box(stream.sample()))
  });
  for p in [16, 32, 64, 96, 128, 256, 512] {
    group.bench_with_input(BenchmarkId::new("sample_f32", p), &p, |b, &p| {
      let mut stream = SimdWishart::<f32>::new((p + 8) as f32, Array2::eye(p)).seeded(&Unseeded);
      b.iter(|| black_box(stream.sample()))
    });
    group.bench_with_input(BenchmarkId::new("sample_f64", p), &p, |b, &p| {
      let mut stream = SimdWishart::<f64>::new((p + 8) as f64, Array2::eye(p)).seeded(&Unseeded);
      b.iter(|| black_box(stream.sample()))
    });
  }
  group.finish();

  let mut group = c.benchmark_group("Wishart/dispatch");
  group
    .sample_size(15)
    .warm_up_time(Duration::from_millis(100))
    .measurement_time(Duration::from_millis(400));
  for p in [63, 64, 65, 72, 80, 95, 96, 97] {
    macro_rules! measure {
      ($t:ty) => {{
        let scale = Array2::from_shape_fn((p, p), |(i, j)| if i == j { 2.0 } else { 0.125 });
        let nu = (p + 8) as $t;
        // The layout conversion belongs to construction and is paid once per stream.
        group.bench_function(
          BenchmarkId::new(concat!("setup_", stringify!($t)), p),
          |b| {
            b.iter_batched(
              || scale.clone(),
              |v| SimdWishart::<$t>::new(nu, v),
              BatchSize::SmallInput,
            );
          },
        );
        let mut draws = SimdWishart::<$t>::new(nu, scale).seeded(&Deterministic::new(7));
        group.bench_function(BenchmarkId::new(concat!("draw_", stringify!($t)), p), |b| {
          b.iter(|| draws.sample())
        });
      }};
    }
    measure!(f32);
    measure!(f64);
  }
  group.finish();

  let mut group = c.benchmark_group("Wishart/inverse");
  group
    .sample_size(15)
    .warm_up_time(Duration::from_millis(150))
    .measurement_time(Duration::from_millis(500));
  for p in [3, 16, 64, 65, 128] {
    group.bench_with_input(BenchmarkId::from_parameter(p), &p, |b, &p| {
      let mut stream =
        SimdWishart::<f64>::new((p + 8) as f64, Array2::eye(p)).seeded(&Deterministic::new(7));
      b.iter(|| stream.sample_inverse().unwrap())
    });
  }
  group.finish();
}

pub(super) fn bench_cholesky_layouts(c: &mut Criterion) {
  let mut group = c.benchmark_group("cholesky_f64");
  group
    .sample_size(15)
    .warm_up_time(Duration::from_millis(250))
    .measurement_time(Duration::from_secs(1));
  for n in [8, 17, 64, 129, 256] {
    let a = Array2::from_shape_fn((n, n), |(i, j)| if i == j { 2.0 } else { 0.125 });
    let mut padded = Array2::zeros((2 * n, 3 * n));
    padded.slice_mut(s![..;-2, ..;3]).assign(&a);
    for (layout, view) in [
      ("row", a.view()),
      ("transpose", a.t()),
      ("sliced", padded.slice(s![..;-2, ..;3])),
    ] {
      group.bench_function(BenchmarkId::new(format!("{layout}/factor"), n), |b| {
        b.iter(|| black_box(linalg::is_spd(black_box(view))));
      });
      group.bench_function(BenchmarkId::new(format!("{layout}/owned"), n), |b| {
        b.iter(|| black_box(linalg::spd_cholesky_lower(black_box(view)).unwrap()));
      });
    }
  }
  group.finish();
}
