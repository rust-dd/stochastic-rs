use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::volatility::common::synthetic_surface_dataset;

const N_T: usize = 2;
const N_K: usize = 5;

fn trained() -> Result<StochVolNn> {
  let (lb, ub) = ([0.0_f32; 2], [1.0_f32; 2]);
  let spec = StochVolModelSpec::new(
    "bridge",
    8,
    lb.to_vec(),
    ub.to_vec(),
    vec![1.1, 0.8, 1.2, 0.9, 1.0],
    vec![0.5, 1.0],
  )?;
  let (params, surfaces) = synthetic_surface_dataset(&lb, &ub, 64, N_T * N_K, 5);
  let mut nn = StochVolNn::new(spec, &Device::Cpu, &Deterministic::new(5))?;
  let cfg = TrainConfig {
    epochs: 3,
    ..TrainConfig::default()
  };
  nn.train(&params, &surfaces, &cfg)?;
  Ok(nn)
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
  std::env::temp_dir().join(format!("stochastic_rs_model_{tag}_{}", std::process::id()))
}

#[cfg(feature = "quant")]
#[test]
fn surface_bridge_pairs_each_strike_with_its_own_column() -> Result<()> {
  let nn = trained()?;
  let params = [0.3_f32, 0.6];
  let flat = nn.predict_surface(&params)?;
  let surface = nn.predict_implied_vol_surface(&params, 100.0, &[100.0; N_T])?;
  let want = [0.8, 0.9, 1.0, 1.1, 1.2].map(|k| k * 100.0);
  assert_eq!(surface.strikes(), want);
  for t in 0..N_T {
    for (j, strike) in nn.spec().strikes.iter().enumerate() {
      let k = surface
        .strikes()
        .iter()
        .position(|s| *s == strike * 100.0)
        .unwrap();
      assert_eq!(surface.ivs()[[t, k]], f64::from(flat[t * N_K + j]));
    }
  }
  Ok(())
}

#[cfg(feature = "quant")]
#[test]
fn a_wrong_forward_count_or_spot_is_an_error() -> Result<()> {
  let nn = trained()?;
  let params = [0.3_f32, 0.6];
  assert!(
    nn.predict_implied_vol_surface(&params, 100.0, &[100.0])
      .is_err()
  );
  for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
    assert!(
      nn.predict_implied_vol_surface(&params, 100.0, &[100.0, bad])
        .is_err()
    );
  }
  assert!(
    nn.predict_implied_vol_surface(&params, 0.0, &[1.0; N_T])
      .is_err()
  );
  assert!(
    nn.predict_implied_vol_surface(&params, f64::NAN, &[1.0; N_T])
      .is_err()
  );
  Ok(())
}

#[test]
fn the_grid_survives_save_and_load() -> Result<()> {
  let nn = trained()?;
  let dir = temp_dir("grid");
  nn.save(&dir)?;
  let back = StochVolNn::load("bridge", &dir, &Device::Cpu);
  let _ = fs::remove_dir_all(&dir);
  let back = back?;
  assert_eq!(back.spec().strikes, nn.spec().strikes);
  assert_eq!(back.spec().maturities, nn.spec().maturities);
  Ok(())
}

#[test]
fn a_format_1_directory_is_rejected_with_a_retrain_message() -> Result<()> {
  let nn = trained()?;
  let dir = temp_dir("v1");
  nn.save(&dir)?;
  let meta = dir.join(META_FILE);
  let old = fs::read_to_string(&meta)?.replacen("version=2", "version=1", 1);
  fs::write(&meta, old)?;
  let result = StochVolNn::load("bridge", &dir, &Device::Cpu);
  let _ = fs::remove_dir_all(&dir);
  let message = format!(
    "{:#}",
    result.expect_err("a format 1 directory must not load")
  );
  assert!(
    message.contains("format 1")
      && message.contains("only format 2")
      && message.contains("no grid"),
    "{message}"
  );
  Ok(())
}

#[cfg(feature = "quant")]
#[test]
fn a_hand_built_bad_grid_or_an_overflowing_spot_is_an_error_not_a_panic() -> Result<()> {
  let mut nn = trained()?;
  let params = [0.3_f32, 0.6];
  assert!(
    nn.predict_implied_vol_surface(&params, f64::MAX, &[1.0; N_T])
      .is_err()
  );
  nn.spec.maturities = vec![1.0, 0.5];
  assert!(
    nn.predict_implied_vol_surface(&params, 100.0, &[1.0; N_T])
      .is_err()
  );
  nn.spec.maturities = vec![0.5, 1.0];
  nn.spec.strikes[1] = nn.spec.strikes[0];
  assert!(
    nn.predict_implied_vol_surface(&params, 100.0, &[1.0; N_T])
      .is_err()
  );
  Ok(())
}

#[test]
fn resident_batches_replay_the_ndarray_permutation_including_the_tail() -> Result<()> {
  let x = Array2::from_shape_fn((17, 3), |(i, j)| (i * 3 + j) as f32);
  let y = Array2::from_shape_fn((17, 5), |(i, j)| (i * 5 + j) as f32);
  let xt = array2_to_tensor(&x, &Device::Cpu)?;
  let yt = array2_to_tensor(&y, &Device::Cpu)?;
  let mut reference = (0..17usize).collect::<Vec<_>>();
  let mut order = (0..17i64).collect::<Vec<_>>();
  let mut rng = SimdRng::from_seed(73);
  let mut original = SimdRng::from_seed(73);
  for shuffle in [false, true, true, true] {
    let permutation = if shuffle {
      reference.shuffle(&mut original);
      order.shuffle(&mut rng);
      Some(Tensor::from_slice(&order, order.len(), &Device::Cpu)?)
    } else {
      None
    };
    for (batch, rows) in reference.chunks(6).enumerate() {
      let (xb, yb) = batch_rows(&xt, &yt, permutation.as_ref(), batch * 6, rows.len())?;
      for (actual, source) in [(xb, &x), (yb, &y)] {
        let expected = source.select(Axis(0), rows);
        assert_eq!(
          actual.flatten_all()?.to_vec1::<f32>()?,
          expected.as_slice().unwrap()
        );
      }
    }
  }
  Ok(())
}

#[test]
fn shared_elu_slopes_match_each_quotes_backward_gradient() -> Result<()> {
  use candle_core::IndexOp;
  use candle_core::Var;

  for (inputs, width, quotes) in [(2, 8, 10), (5, 30, 88)] {
    let spec = StochVolModelSpec::new(
      "gradient",
      width,
      vec![0.0; inputs],
      vec![1.0; inputs],
      (1..=quotes).map(|k| k as f64).collect(),
      vec![1.0],
    )?;
    let nn = StochVolNn::new(spec, &Device::Cpu, &Deterministic::new(7))?;
    for level in [-0.75_f32, 0.0, 0.5] {
      let x = Var::from_slice(&vec![level; inputs], (1, inputs), &Device::Cpu)?;
      let output = nn.model.forward(x.as_tensor())?;
      let (y, jacobian) = nn.model.forward_with_jacobian(x.as_tensor())?;
      assert_eq!(y.to_vec2::<f32>()?, output.to_vec2::<f32>()?);
      let rows = jacobian.to_vec2::<f32>()?;
      for (k, row) in rows.iter().enumerate() {
        let grads = output.i((0, k))?.backward()?;
        let expected = grads
          .get(x.as_tensor())
          .unwrap()
          .flatten_all()?
          .to_vec1::<f32>()?;
        assert_eq!(*row, expected, "quote {k}, input {level}");
      }
    }
  }
  Ok(())
}

#[test]
fn batched_surfaces_preserve_row_order_and_scaling() -> Result<()> {
  let nn = trained()?;
  let params =
    ndarray::array![[0.8, 0.3, 0.0, 0.8, 1.1], [1.0, 0.6, 0.0, 1.0, -0.1]].reversed_axes();
  let batch = nn.predict_surfaces(&params)?;
  assert_eq!(batch.dim(), (params.nrows(), N_T * N_K));
  for (input, actual) in params.rows().into_iter().zip(batch.rows()) {
    let single = nn.predict_surface(&[input[0], input[1]])?;
    for (&x, y) in actual.iter().zip(single) {
      assert!((x - y).abs() <= 8.0 * f32::EPSILON * y.abs().max(1.0));
    }
  }
  assert_eq!(
    nn.predict_surfaces(&Array2::zeros((0, 2)))?.dim(),
    (0, N_T * N_K)
  );
  assert!(nn.predict_surfaces(&Array2::zeros((0, 3))).is_err());
  Ok(())
}
