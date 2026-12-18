//! Benchmarks for the microstructure / optimal-execution module.

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use ndarray::Array1;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::quant::microstructure::AlmgrenChrissParams;
use stochastic_rs::quant::microstructure::ImpactKernel;
use stochastic_rs::quant::microstructure::corwin_schultz_spread;
use stochastic_rs::quant::microstructure::multi_period_kyle;
use stochastic_rs::quant::microstructure::optimal_execution;
use stochastic_rs::quant::microstructure::propagator_impact_path;
use stochastic_rs::quant::microstructure::roll_spread;
use stochastic_rs::quant::microstructure::single_period_kyle;
use stochastic_rs::quant::order_book::OrderBook;
use stochastic_rs::quant::order_book::Side;
use stochastic_rs::simd_rng::Deterministic;

fn signed_orders(n: usize, seed: u64) -> Array1<f64> {
  let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed));
  let mut z = vec![0.0_f64; n];
  dist.fill_slice(&mut z);
  Array1::from_iter(z.iter().map(|&v| if v >= 0.0 { 1.0 } else { -1.0 }))
}

fn bench_almgren_chriss(c: &mut Criterion) {
  let p = AlmgrenChrissParams::new(Side::Sell, 50_000.0_f64, 1.0, 200, 0.02, 1e-7, 1e-5, 1.0);
  c.bench_function("almgren_chriss_n200", |b| {
    b.iter(|| std::hint::black_box(optimal_execution(&p)));
  });
}

fn bench_kyle(c: &mut Criterion) {
  c.bench_function("kyle_single_period", |b| {
    b.iter(|| std::hint::black_box(single_period_kyle(1.0_f64, 1.0)));
  });
  c.bench_function("kyle_multi_period_n50", |b| {
    b.iter(|| std::hint::black_box(multi_period_kyle(1.0_f64, 1.0, 50)));
  });
}

fn bench_impact(c: &mut Criterion) {
  let v = signed_orders(10_000, 5);
  c.bench_function("propagator_impact_path_10k", |b| {
    b.iter(|| {
      std::hint::black_box(propagator_impact_path(
        v.view(),
        ImpactKernel::PowerLaw,
        1e-4,
        0.5,
      ))
    });
  });
}

fn bench_spread(c: &mut Criterion) {
  let mut dist = SimdNormal::<f64>::new(100.0, 0.05).seeded(&Deterministic::new(7));
  let mut buf = vec![0.0_f64; 50_000];
  dist.fill_slice(&mut buf);
  let p = Array1::from(buf);
  c.bench_function("roll_spread_50k", |b| {
    b.iter(|| std::hint::black_box(roll_spread(p.view())));
  });
  let highs = Array1::from_iter((0..1_000).map(|i| 100.0 + 0.5 * (i as f64).sin().abs() + 1.0));
  let lows = Array1::from_iter((0..1_000).map(|i| 100.0 + 0.5 * (i as f64).sin().abs() - 1.0));
  c.bench_function("corwin_schultz_1k", |b| {
    b.iter(|| std::hint::black_box(corwin_schultz_spread(highs.view(), lows.view())));
  });
}

fn bench_order_book(c: &mut Criterion) {
  let mut group = c.benchmark_group("microstructure/order_book");
  for depth in [16, 512, 4_096] {
    let mut book = OrderBook::new();
    let mut queue = OrderBook::new();
    for i in 0..depth {
      book.add_order(Side::Sell, 100.0 + i as f64, 1.0);
      queue.add_order(Side::Sell, 100.0, 1.0);
    }
    group.bench_function(BenchmarkId::new("sweep", depth), |b| {
      b.iter_batched_ref(
        || book.clone(),
        |book| book.execute_order(Side::Buy, depth as f64),
        BatchSize::PerIteration,
      )
    });
    group.bench_function(BenchmarkId::new("cancel_middle", depth), |b| {
      b.iter_batched_ref(
        || queue.clone(),
        |book| book.cancel_order(depth / 2),
        BatchSize::PerIteration,
      )
    });
    // Keep the best ask resting through warm-up and all timed iterations.
    book.add_order(Side::Sell, 100.0, 1e12);
    book.execute_order(Side::Buy, 1.0);
    group.bench_function(BenchmarkId::new("one_fill", depth), |b| {
      b.iter(|| book.execute_order(Side::Buy, 1.0))
    });
    group.bench_function(BenchmarkId::new("cross_limit", depth), |b| {
      b.iter(|| book.add_order(Side::Buy, 100.0 + depth as f64, 1.0))
    });
  }
  group.finish();
}

criterion_group!(
  benches,
  bench_almgren_chriss,
  bench_kyle,
  bench_impact,
  bench_spread,
  bench_order_book
);
criterion_main!(benches);
