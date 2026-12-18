//! Monte Carlo estimators and exposure grids bound scratch space by chunk size.

use std::alloc::GlobalAlloc;
use std::alloc::Layout;
use std::alloc::System;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use ndarray::Array1;
use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_quant::OptionType;
use stochastic_rs_quant::curves::DiscountCurve;
use stochastic_rs_quant::curves::InterpolationMethod;
use stochastic_rs_quant::pricing::barrier::BarrierType;
use stochastic_rs_quant::pricing::barrier::McBarrierPricer;
use stochastic_rs_quant::pricing::basket::BasketAverageType;
use stochastic_rs_quant::pricing::basket::McBasketPricer;
use stochastic_rs_quant::pricing::bermudan::generate_gbm_paths;
use stochastic_rs_quant::pricing::exotic::BarrierOption;
use stochastic_rs_quant::risk::xva::irs::HullWhiteSwapExposure;
use stochastic_rs_stochastic::mc::antithetic;
use stochastic_rs_stochastic::mc::stratified;
use stochastic_rs_stochastic::params::VarianceBoundary;
use stochastic_rs_stochastic::process::lfsm::Lfsm;
use stochastic_rs_stochastic::traits::PathSampler;
use stochastic_rs_stochastic::traits::ProcessExt;
use stochastic_rs_stochastic::volatility::fheston::Fheston;
use stochastic_rs_stochastic::volatility::heston2d::Heston2D;
use stochastic_rs_stochastic::volatility::rough_bergomi::RoughBergomi;

static CALLS: AtomicUsize = AtomicUsize::new(0);

static LIVE: AtomicUsize = AtomicUsize::new(0);

static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    let ptr = unsafe { System.alloc(layout) };
    if !ptr.is_null() {
      CALLS.fetch_add(1, Ordering::SeqCst);
      let live = LIVE.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
      PEAK.fetch_max(live, Ordering::SeqCst);
    }
    ptr
  }

  unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
    unsafe { System.dealloc(ptr, layout) };
    LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
  }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn measure<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
  let base = LIVE.load(Ordering::SeqCst);
  PEAK.store(base, Ordering::SeqCst);
  let before = CALLS.load(Ordering::SeqCst);
  let result = f();
  let calls = CALLS.load(Ordering::SeqCst) - before;
  (result, calls, PEAK.load(Ordering::SeqCst) - base)
}

fn check_refills<P: ProcessExt<f64>>(process: P) {
  let mut sampler = process.sampler();
  let mut out = sampler.sample();
  sampler.sample_into(&mut out);
  let (_, calls, peak) = measure(|| {
    for _ in 0..4 {
      sampler.sample_into(std::hint::black_box(&mut out));
    }
  });
  assert_eq!((calls, peak), (0, 0), "{}", std::any::type_name::<P>());
}

fn warmed_path_buffers() {
  let seed = || Deterministic::new(73);
  let n = 253;
  check_refills(Fheston::new(
    0.12,
    0.2,
    0.04,
    2.0,
    0.3,
    None,
    None,
    None,
    n,
    seed(),
  ));
  check_refills(Heston2D::new(
    [0.0; 2],
    [0.04; 2],
    [0.01; 2],
    [0.04; 2],
    [2.0; 2],
    [0.3; 2],
    [0.3, -0.5, 0.0, 0.0, -0.5, 0.3],
    n,
    None,
    VarianceBoundary::Absorption,
    seed(),
  ));
  check_refills(Lfsm::new(1.7, 0.2, 0.8, 1.0, n, None, None, seed()));
  check_refills(RoughBergomi::new(
    0.12,
    1.2,
    0.2,
    100.0,
    0.01,
    -0.6,
    n,
    None,
    seed(),
  ));
}

fn streaming_estimates() {
  let n = 65_537;
  let payoff = |z: &Array1<f64>| z[0].max(0.0);
  let pairs = |paths| antithetic::estimate_par(paths, 7, payoff, &Deterministic::new(31));
  pairs(1025);
  let (est, calls, peak) = measure(|| pairs(n));
  assert_eq!(est.n_samples, n);
  assert!(calls < 256, "{calls} allocations for {n} antithetic pairs");
  assert!(peak < 4 * n, "{peak} bytes for {n} antithetic pairs");

  for dim in [1, 8] {
    let run = |paths| stratified::estimate(paths, dim, payoff, &Deterministic::new(37));
    run(1025);
    let (est, calls, peak) = measure(|| run(n));
    assert_eq!(est.n_samples, n);
    assert!(
      calls < 32,
      "{calls} allocations for {n} strata in {dim} dimensions"
    );
    // Even one column of the full draw matrix would exceed this bound.
    assert!(peak < n, "{peak} bytes for {n} strata in {dim} dimensions");
  }
}

// Keep all cases in one test because the allocator sees every thread in this binary.
#[test]
fn monte_carlo_reuses_scratch_across_paths() {
  warmed_path_buffers();
  streaming_estimates();
  let option = BarrierOption {
    strike: 100.0,
    barrier: 130.0,
    rebate: 0.0,
    barrier_type: BarrierType::UpAndOut,
    option_type: OptionType::Call,
  };
  let price = |n_paths| {
    McBarrierPricer::new(0.2, n_paths, 1)
      .with_seed(Deterministic::new(1))
      .price(&option, 100.0, 0.03, 0.0, 1.0)
  };
  // The first call starts rayon's pool, whose allocations are not the estimate's.
  price(1_024);
  let n = 1 << 18;
  let (est, calls, peak) = measure(|| price(n));
  assert_eq!(est.n_samples, n);
  assert!(calls < n / 16, "{calls} allocations for {n} barrier paths");
  assert!(peak < n, "{peak} bytes for {n} barrier paths");

  for avg in [BasketAverageType::Arithmetic, BasketAverageType::Geometric] {
    let pricer = McBasketPricer::new(
      array![0.2, 0.3, 0.5],
      avg,
      array![0.2, 0.25, 0.3],
      array![[1.0, 0.3, 0.4], [0.3, 1.0, 0.5], [0.4, 0.5, 1.0]],
      n,
    )
    .with_seed(Deterministic::new(17));
    let spots = array![90.0, 100.0, 110.0];
    let yields = array![0.01, 0.02, 0.03];
    let (est, calls, peak) =
      measure(|| pricer.price_call(spots.view(), 100.0, 0.05, yields.view(), 1.0));
    assert_eq!(est.n_samples, n);
    assert!(
      calls < n / 16,
      "{calls} allocations for {n} {avg:?} basket paths"
    );
    assert!(peak < 2 * n, "{peak} bytes for {n} {avg:?} basket paths");
  }

  let rows = 10_001;
  let (grid, calls, peak) = measure(|| {
    generate_gbm_paths(
      100.0,
      0.03,
      0.01,
      0.2,
      1.0,
      rows,
      64,
      &Deterministic::new(17),
    )
  });
  assert_eq!(grid.dim(), (rows, 65));
  assert!(calls < rows / 8, "{calls} allocations for {rows} rows");
  assert!(
    peak < grid.len() * 12,
    "{peak} bytes for {} values",
    grid.len()
  );

  let curve = DiscountCurve::from_zero_rates(
    array![0.25, 1.0, 5.0, 20.0].view(),
    array![0.02, 0.023, 0.03, 0.033].view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let times = (1..=40).map(|i| i as f64 * 0.5).collect();
  let swap = HullWhiteSwapExposure::new(0.1, 0.01, 1e6, 0.03, times, 0.5).with_steps_per_year(12);
  let rows = 1_024;
  let (mtm, calls, peak) = measure(|| swap.mtm_matrix(&curve, rows, &Deterministic::new(42)));
  assert_eq!(mtm.dim(), (rows, 40));
  // Retaining the 241-point factor paths would cost more than six times the output alone.
  assert!(calls < rows / 2, "{calls} allocations for {rows} swaps");
  assert!(
    peak < 3 * mtm.len() * size_of::<f64>(),
    "{peak} bytes for {rows} swaps"
  );
}
