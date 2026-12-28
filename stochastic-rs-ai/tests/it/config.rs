use anyhow::Result;
use stochastic_rs_ai::volatility::common::StochVolModelSpec;
use stochastic_rs_ai::volatility::common::TrainConfig;
use stochastic_rs_core::simd_rng::Deterministic;

#[test]
fn training_options_preserve_the_seeded_defaults() {
  let cfg = TrainConfig::default();
  assert_eq!(cfg.device_data_budget_bytes, 64 * 1024 * 1024);
  assert_eq!(
    (cfg.test_ratio, cfg.batch_size, cfg.epochs),
    (0.15, 32, 200)
  );
  assert_eq!(
    (cfg.learning_rate, cfg.random_seed.current(), cfg.shuffle),
    (1e-3, 42, true)
  );

  let tuned = cfg
    .with_batch_size(8)
    .with_device_data_budget_bytes(4096)
    .with_epochs(4)
    .with_learning_rate(2e-3)
    .with_test_ratio(0.25)
    .with_random_seed(Deterministic::new(17))
    .with_shuffle(false);
  assert_eq!(tuned.device_data_budget_bytes, 4096);
  assert_eq!(
    (tuned.test_ratio, tuned.batch_size, tuned.epochs),
    (0.25, 8, 4)
  );
  assert_eq!(
    (
      tuned.learning_rate,
      tuned.random_seed.current(),
      tuned.shuffle
    ),
    (2e-3, 17, false)
  );
}

fn spec() -> StochVolModelSpec {
  StochVolModelSpec::new("toy", 8, vec![0.0], vec![1.0], vec![1.0], vec![0.5]).unwrap()
}

#[test]
fn changing_the_input_dimension_and_grid_preserves_network_column_order() -> Result<()> {
  let changed = spec()
    .with_model_id("wider")
    .with_hidden_dim(16)?
    .with_param_bounds(vec![-1.0, 0.2], vec![1.5, 2.5])?
    .with_strikes(vec![1.1, 0.9])?
    .with_maturities(vec![0.5, 1.0, 2.0])?;
  assert_eq!(changed.model_id, "wider");
  assert_eq!(changed.hidden_dim, 16);
  assert_eq!(changed.param_lb, [-1.0, 0.2]);
  assert_eq!(changed.param_ub, [1.5, 2.5]);
  assert_eq!(changed.strikes, [1.1, 0.9]);
  assert_eq!(changed.maturities, [0.5, 1.0, 2.0]);
  assert_eq!((changed.input_dim(), changed.output_dim()), (2, 6));
  Ok(())
}

#[test]
fn changing_the_spec_checks_bounds_and_grid_like_construction() {
  assert!(spec().with_hidden_dim(0).is_err());
  assert!(spec().with_param_bounds(vec![1.0], vec![1.0]).is_err());
  assert!(
    spec()
      .with_param_bounds(vec![0.0], vec![f32::INFINITY])
      .is_err()
  );
  assert!(spec().with_param_bounds(vec![1.0], vec![]).is_err());
  assert!(spec().with_strikes(vec![1.0, 1.0]).is_err());
  assert!(spec().with_maturities(vec![1.0, 0.5]).is_err());
}
