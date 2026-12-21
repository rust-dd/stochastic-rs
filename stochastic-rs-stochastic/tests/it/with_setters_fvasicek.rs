use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_stochastic::device::Cpu;
use stochastic_rs_stochastic::diffusion::fou::Fou;
use stochastic_rs_stochastic::interest::fvasicek::Fvasicek;
use stochastic_rs_stochastic::traits::ProcessExt;

fn model(seed: u64) -> Fvasicek<f64, Deterministic> {
  Fvasicek::new(
    0.7,
    0.5,
    0.04,
    0.01,
    32,
    Some(0.05),
    Some(1.0),
    Deterministic::new(seed),
  )
}

#[test]
fn changing_the_grid_continues_the_child_stream_after_sampling() {
  let process = model(13);
  let parent = Deterministic::new(13);
  let initial = Fou::new(
    0.7,
    0.5,
    0.04,
    0.01,
    32,
    Some(0.05),
    Some(1.0),
    parent.derive(),
  );
  assert_eq!(process.sample(), initial.sample());

  let next = initial.seed().clone();
  let changed = process
    .with_backend(Cpu)
    .with_points(65)
    .with_horizon(Some(2.0))
    .with_hurst(0.3)
    .with_mu(0.02)
    .with_theta(0.8)
    .with_sigma(0.1)
    .with_x0(None);
  assert_eq!(changed.backend(), &Cpu);
  assert_eq!(changed.seed().current(), parent.current());
  assert_eq!(changed.fou().seed().current(), next.current());
  assert_eq!(
    (changed.n(), changed.t(), changed.hurst()),
    (65, Some(2.0), 0.3)
  );
  assert_eq!(
    (changed.theta(), changed.mu(), changed.sigma(), changed.x0()),
    (0.8, 0.02, 0.1, None)
  );
  let wanted = Fou::new(0.3, 0.8, 0.02, 0.1, 65, None, Some(2.0), next);
  assert_eq!(changed.sample(), wanted.sample());
  assert_eq!(changed.sample(), wanted.sample());
}

#[test]
fn replacing_the_seed_restarts_both_streams_like_fresh_construction() {
  let first = model(13);
  let _ = first.sample();
  let changed = first.with_seed(Deterministic::new(37));
  let fresh = model(37);
  assert_eq!(changed.seed().current(), fresh.seed().current());
  assert_eq!(changed.fou().seed().current(), fresh.fou().seed().current());
  assert_eq!(changed.sample(), fresh.sample());
  assert_eq!(changed.sample_par(3), fresh.sample_par(3));
}

#[cfg(metal_backend)]
#[test]
fn rebuilding_the_host_stream_preserves_the_device_handle() {
  use stochastic_rs_stochastic::device::Metal;

  let backend = Metal::new(3).with_batch_budget(12345);
  let process =
    Fvasicek::<f32, _>::new(0.7, 0.5, 0.04, 0.01, 32, None, None, Deterministic::new(13))
      .with_backend(backend.clone())
      .with_points(65)
      .with_seed(Deterministic::new(37));
  assert_eq!(process.backend(), &backend);
}
