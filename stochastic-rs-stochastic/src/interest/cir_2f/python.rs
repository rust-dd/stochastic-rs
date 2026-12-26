use super::*;

fn factor<T: FloatExt, S: SeedExt>(
  values: [f64; 4],
  n: usize,
  t: Option<f64>,
  boundary: crate::params::VarianceBoundary,
  seed: &S,
) -> Cir<T, S> {
  let [speed, mean, sigma, x0] = values.map(T::from_f64_fast);
  Cir::new(
    speed,
    mean,
    sigma,
    n,
    Some(x0),
    t.map(T::from_f64_fast),
    boundary,
    seed.clone(),
  )
}

py_typed_process!(
  /// Sum of two CIR factors (speed, mean, volatility, initial value) and a callable shift.
  PyCir2F, Cir2F, "Cir2F",
  sig: (x, y, phi, n, t=None, boundary=None),
  params: (
    x: [f64; 4],
    y: [f64; 4],
    phi: crate::python_params::Callable,
    n: usize,
    t: Option<f64>,
    boundary: Option<crate::python_params::PyVarianceBoundary>,
  ),
  shape: |p| Some(&[p.x.n][..]),
  callbacks: [phi],
  build: |F, src| {
    let factor =
      |values| factor::<F, _>(values, n, t, crate::python_params::boundary(boundary), &src);
    Cir2F::new(factor(x), factor(y), Fn1D::Py(phi.0), src)
  },
);
