use super::*;

py_typed_process!(
  /// Regime-switching prices and the realized Markov states.
  PyRegimeSwitchingDiffusion, RegimeSwitchingDiffusion, "RegimeSwitchingDiffusion",
  sig: (mu, q_matrix, vols, initial_state, n, s0, t=None),
  params: (
    mu: f64,
    q_matrix: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
    vols: Vec<f64>,
    initial_state: usize,
    n: usize,
    s0: f64,
    t: Option<f64>,
  ),
  shape: |p| Some(&[2, p.n][..]),
  build: |F, src| {
    RegimeSwitchingDiffusion::new(
      mu as F,
      q_matrix.as_array().mapv(|x| x as F),
      ndarray::Array1::from_iter(vols.into_iter().map(|x| x as F)),
      initial_state,
      n,
      s0 as F,
      t.map(|x| x as F),
      src,
    )
  },
);
