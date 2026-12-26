// docs: processes#generic-sde-solver
use stochastic_rs::ndarray::Array1;
use stochastic_rs::ndarray::Array2;
use stochastic_rs::ndarray::array;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::sde::NoiseModel;
use stochastic_rs::stochastic::sde::Sde;
use stochastic_rs::stochastic::sde::SdeMethod;

#[test]
fn solve_a_scalar_sde() {
  let (mu, sigma) = (0.05_f64, 0.2_f64);
  let sde = Sde::new(
    move |x: &Array1<f64>, _t: f64| array![mu * x[0]],
    move |x: &Array1<f64>, _t: f64| Array2::from_elem((1, 1), sigma * x[0]),
    NoiseModel::Gaussian,
    None,
  );
  // paths: [n_paths, steps + 1, dim] = [100, 1001, 1]
  let paths = sde.solve(
    &array![100.0],
    0.0,
    1.0,
    1000,
    100,
    SdeMethod::Milstein,
    &Deterministic::new(42),
  );
  assert_eq!(paths.dim(), (100, 1001, 1));
}
