use super::*;

py_typed_process!(
  /// Spot-measure LIBOR forwards on a tenor grid with optional cross-rate correlation.
  PyLmm, Lmm, "Lmm",
  sig: (tenor, l0, sigma, n, t=None, correlation=None),
  params: (
    tenor: Vec<f64>,
    l0: Vec<f64>,
    sigma: Vec<f64>,
    n: usize,
    t: Option<f64>,
    correlation: Option<numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>>,
  ),
  shape: |p| Some(&[p.l0.len(), p.n][..]),
  build: |F, src| {
    let model = Lmm::new(
      ndarray::Array1::from_iter(tenor.into_iter().map(|x| x as F)),
      ndarray::Array1::from_iter(l0.into_iter().map(|x| x as F)),
      ndarray::Array1::from_iter(sigma.into_iter().map(|x| x as F)),
      n,
      t.map(|x| x as F),
      src,
    );
    match correlation {
      Some(rho) => model.with_correlation(rho.as_array().mapv(|x| x as F)),
      None => model,
    }
  },
);
