use ndarray::Array1;
use ndarray::Array2;

use super::calibrator::HestonCalibrator;
use super::lsq::HestonProblem;
use super::params::HestonJacobianMethod;
use super::params::P_KAPPA;
use super::params::P_SIGMA;
use super::params::P_THETA;
use super::params::P_V0;
use super::params::RHO_BOUND;
use super::transform::apply_chain_rule;
use super::transform::canonicalize;
use super::transform::from_optimizer_coordinates;
use super::transform::to_optimizer_coordinates;
use crate::OptionQuote;
use crate::OptionType;
use crate::calibration::least_squares::LeastSquaresProblem;
use crate::pricing::heston::HestonParams;
use crate::traits::Calibrator;

fn non_feller_params() -> HestonParams {
  HestonParams {
    v0: 0.04,
    kappa: 0.8,
    theta: 0.03,
    sigma: 0.5,
    rho: -0.7,
  }
}

fn synthetic_calibrator(
  truth: &HestonParams,
  initial: HestonParams,
  method: HestonJacobianMethod,
) -> HestonCalibrator {
  let mut quotes = [0.25, 0.75, 1.25]
    .into_iter()
    .flat_map(|tau| [80.0, 90.0, 100.0, 110.0, 120.0].map(|k| (k, tau)))
    .map(|(k, tau)| OptionQuote::new(k, tau, 0.0, OptionType::Call))
    .collect::<Vec<_>>();
  let market = HestonCalibrator::new(100.0, 0.02, 0.01, quotes.clone())
    .compute_model_prices_for_numeric(truth);
  for (quote, price) in quotes.iter_mut().zip(market) {
    quote.price = price;
  }
  HestonCalibrator::new(100.0, 0.02, 0.01, quotes)
    .with_start(initial)
    .with_jacobian_method(method)
}

fn problem(calibrator: &HestonCalibrator) -> HestonProblem<'_> {
  HestonProblem::new(calibrator, calibrator.start.unwrap())
}

fn assert_jacobians_close(left: &Array2<f64>, right: &Array2<f64>) {
  assert_eq!(left.shape(), right.shape());
  for row in 0..left.nrows() {
    for column in 0..left.ncols() {
      let scale = 1.0 + left[(row, column)].abs().max(right[(row, column)].abs());
      let relative = (left[(row, column)] - right[(row, column)]).abs() / scale;
      assert!(
        relative < 7e-3,
        "Jacobian mismatch at ({row}, {column}): left={}, right={}, relative={relative}",
        left[(row, column)],
        right[(row, column)]
      );
    }
  }
}

#[test]
fn bounded_transform_is_finite_monotone_and_round_trips() {
  let params = non_feller_params();
  let coordinates = to_optimizer_coordinates(&params);
  let round_trip = from_optimizer_coordinates(coordinates.view());
  assert!((round_trip.v0 - params.v0).abs() < 1e-12);
  assert!((round_trip.kappa - params.kappa).abs() < 1e-12);
  assert!((round_trip.theta - params.theta).abs() < 1e-12);
  assert!((round_trip.sigma - params.sigma).abs() < 1e-12);
  assert!((round_trip.rho - params.rho).abs() < 1e-12);

  let mut previous = from_optimizer_coordinates(Array1::from_elem(5, -4.0).view());
  for coordinate in [-2.0, 0.0, 2.0, 4.0] {
    let current = from_optimizer_coordinates(Array1::from_elem(5, coordinate).view());
    assert!(current.v0 > previous.v0);
    assert!(current.kappa > previous.kappa);
    assert!(current.theta > previous.theta);
    assert!(current.sigma > previous.sigma);
    assert!(current.rho > previous.rho);
    previous = current;
  }
}

#[test]
fn exact_box_boundaries_are_moved_to_a_finite_interior_point() {
  let boundary = HestonParams {
    v0: P_V0.0,
    kappa: P_KAPPA.1,
    theta: P_THETA.0,
    sigma: P_SIGMA.1,
    rho: -RHO_BOUND,
  };
  let coordinates = to_optimizer_coordinates(&boundary);
  assert!(coordinates.iter().all(|value| value.is_finite()));
  let interior = canonicalize(&boundary);
  assert!(interior.v0 > P_V0.0 && interior.v0 < P_V0.1);
  assert!(interior.kappa > P_KAPPA.0 && interior.kappa < P_KAPPA.1);
  assert!(interior.theta > P_THETA.0 && interior.theta < P_THETA.1);
  assert!(interior.sigma > P_SIGMA.0 && interior.sigma < P_SIGMA.1);
  assert!(interior.rho > -RHO_BOUND && interior.rho < RHO_BOUND);
}

#[test]
fn least_squares_set_params_is_monotone_without_periodic_reflection() {
  let truth = non_feller_params();
  let calibrator = synthetic_calibrator(&truth, truth, HestonJacobianMethod::NumericFiniteDiff);
  let mut problem = problem(&calibrator);
  problem.set_params(Array1::from_elem(5, -3.0).view());
  let lower = problem.effective_params();
  problem.set_params(Array1::from_elem(5, 3.0).view());
  let upper = problem.effective_params();

  assert!(upper.v0 > lower.v0);
  assert!(upper.kappa > lower.kappa);
  assert!(upper.theta > lower.theta);
  assert!(upper.sigma > lower.sigma);
  assert!(upper.rho > lower.rho);
}

/// A NaN coordinate leaves its value NaN through the box's projection, which is no model: its
/// rows are NaN, one per quote and the Feller row, and it has no Jacobian.
#[test]
fn a_nan_coordinate_has_nan_rows_and_no_jacobian() {
  let truth = non_feller_params();
  for method in [
    HestonJacobianMethod::CuiAnalytic,
    HestonJacobianMethod::NumericFiniteDiff,
  ] {
    let calibrator = synthetic_calibrator(&truth, truth, method);
    for weight in [None, Some(1.0)] {
      for j in 0..5 {
        let mut problem = problem(&calibrator);
        problem.feller_row_weight = weight;
        let mut x = problem.params();
        x[j] = f64::NAN;
        problem.set_params(x.view());
        let rows = problem.residuals().unwrap();
        let count = calibrator.quotes.len() + usize::from(weight.is_some());
        let nan = rows.len() == count && rows.iter().all(|r| r.is_nan());
        assert!(
          nan && problem.jacobian().is_none(),
          "{method:?} {weight:?} {j}: {rows}"
        );
      }
    }
  }
}

#[test]
fn analytic_jacobian_includes_the_optimizer_chain_rule() {
  let params = non_feller_params();
  let calibrator = synthetic_calibrator(&params, params, HestonJacobianMethod::CuiAnalytic);
  let coordinates = to_optimizer_coordinates(&params);
  let (_, physical_jacobian) = calibrator
    .compute_model_prices_and_residual_jacobian_cui(&params)
    .unwrap();
  let analytic_optimizer = apply_chain_rule(physical_jacobian, coordinates.view());
  let numeric_optimizer = calibrator.numeric_optimizer_jacobian(&params);
  assert_jacobians_close(&analytic_optimizer, &numeric_optimizer);
}

#[test]
fn analytic_jacobian_differentiates_through_an_active_feller_cap() {
  let params = non_feller_params();
  let mut calibrator = synthetic_calibrator(&params, params, HestonJacobianMethod::CuiAnalytic);
  calibrator.feller_projection = true;
  let mut problem = problem(&calibrator);
  problem.set_params(to_optimizer_coordinates(&params).view());
  let analytic = problem.jacobian().unwrap();
  let numeric = calibrator.numeric_optimizer_jacobian(&problem.free_params());
  assert!(analytic.column(3).iter().all(|value| *value == 0.0));
  assert_jacobians_close(&analytic, &numeric);
}

#[test]
fn feller_overshoot_row_differentiates_like_its_finite_difference() {
  let params = non_feller_params();
  let mut calibrator = synthetic_calibrator(&params, params, HestonJacobianMethod::CuiAnalytic);
  calibrator.feller_projection = true;
  let at = |coordinates: &Array1<f64>| {
    let mut problem = problem(&calibrator);
    problem.feller_row_weight = Some(2.0);
    problem.set_params(coordinates.view());
    problem
  };
  let coordinates = to_optimizer_coordinates(&params);
  let analytic = at(&coordinates).jacobian().unwrap();
  let row = analytic.nrows() - 1;
  let overshoot_at = |coordinates: &Array1<f64>| at(coordinates).residuals().unwrap()[row];
  for column in 0..5 {
    let step = 1e-6 * (1.0 + coordinates[column].abs());
    let mut plus = coordinates.clone();
    let mut minus = coordinates.clone();
    plus[column] += step;
    minus[column] -= step;
    let numeric = (overshoot_at(&plus) - overshoot_at(&minus)) / (2.0 * step);
    assert!(
      (analytic[(row, column)] - numeric).abs() <= 1e-6 * (1.0 + numeric.abs()),
      "column {column}: analytic {}, numeric {numeric}",
      analytic[(row, column)]
    );
  }
}

#[test]
fn least_squares_numeric_path_differentiates_optimizer_coordinates() {
  let params = non_feller_params();
  let calibrator = synthetic_calibrator(&params, params, HestonJacobianMethod::NumericFiniteDiff);
  let expected = calibrator.numeric_optimizer_jacobian(&params);
  let actual = problem(&calibrator).jacobian().unwrap();
  assert_jacobians_close(&actual, &expected);
}

#[test]
fn boundary_adjacent_non_feller_jacobian_remains_finite_and_consistent() {
  let params = HestonParams {
    v0: 0.006,
    kappa: 18.0,
    theta: 0.002,
    sigma: 0.58,
    rho: -0.98,
  };
  assert!(!params.satisfies_feller_condition());
  let calibrator = synthetic_calibrator(&params, params, HestonJacobianMethod::CuiAnalytic);
  let problem = problem(&calibrator);
  let analytic = problem.jacobian().unwrap();
  let numeric = calibrator.numeric_optimizer_jacobian(&problem.effective_params());
  assert!(analytic.iter().all(|value| value.is_finite()));
  assert!(numeric.iter().all(|value| value.is_finite()));
  assert_jacobians_close(&analytic, &numeric);
}

#[test]
fn synthetic_non_feller_surface_converges_from_a_distinct_seed() {
  let truth = non_feller_params();
  let initial = HestonParams {
    v0: 0.075,
    kappa: 2.4,
    theta: 0.075,
    sigma: 0.25,
    rho: -0.2,
  };
  let calibrator = synthetic_calibrator(&truth, initial, HestonJacobianMethod::CuiAnalytic);
  let result = calibrator.calibrate(None).unwrap();

  assert!(result.converged);
  assert!(!result.params.satisfies_feller_condition());
  assert!(result.loss.get(crate::LossMetric::Rmse).is_finite());
  assert!(result.loss.get(crate::LossMetric::Rmse) < 2e-4);
}

#[test]
fn synthetic_surface_can_calibrate_vol_of_vol_above_the_legacy_cap() {
  let truth = HestonParams {
    v0: 0.04,
    kappa: 1.5,
    theta: 0.05,
    sigma: 1.0,
    rho: -0.7,
  };
  let initial = HestonParams {
    v0: 0.06,
    kappa: 2.0,
    theta: 0.07,
    sigma: 0.45,
    rho: -0.4,
  };
  let calibrator = synthetic_calibrator(&truth, initial, HestonJacobianMethod::CuiAnalytic);
  let result = calibrator.calibrate(None).unwrap();

  assert!(result.converged);
  assert!(result.params.sigma > 0.6);
  assert!(result.loss.get(crate::LossMetric::Rmse) < 2e-4);
}
