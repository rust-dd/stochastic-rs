//! `CopulaError` is one `Send + Sync` enum that `?` converts into `anyhow`; each failure has its
//! own variant, and a message names its parameter.

use ndarray::Array2;
use ndarray::array;
use ndarray::s;
use stochastic_rs_copulas::CopulaError;
use stochastic_rs_copulas::bivariate::BivariateFamily;
use stochastic_rs_copulas::bivariate::bb1::Bb1;
use stochastic_rs_copulas::bivariate::bb7::Bb7;
use stochastic_rs_copulas::bivariate::clayton::Clayton;
use stochastic_rs_copulas::bivariate::gaussian::GaussianCopula;
use stochastic_rs_copulas::empirical::EmpiricalCopula2D;
use stochastic_rs_copulas::multivariate::cvine::CVine;
use stochastic_rs_copulas::multivariate::dvine::DVine;
use stochastic_rs_copulas::multivariate::dvine::PairCopula;
use stochastic_rs_copulas::multivariate::fit::SelectionCriterion;
use stochastic_rs_copulas::multivariate::fit::VineStructure;
use stochastic_rs_copulas::multivariate::fit::fit_vine;
use stochastic_rs_copulas::multivariate::gaussian::GaussianMultivariate;
use stochastic_rs_copulas::multivariate::nac::NacNode;
use stochastic_rs_copulas::multivariate::nac::NestedArchimedean;
use stochastic_rs_copulas::multivariate::rvine::RVine;
use stochastic_rs_copulas::multivariate::t::TMultivariate;
use stochastic_rs_copulas::process_coupling::couple_marginals;
use stochastic_rs_copulas::traits::BivariateExt;
use stochastic_rs_copulas::traits::MultivariateExt;
use stochastic_rs_core::simd_rng::Deterministic;

fn assert_send_sync<T: Send + Sync + std::error::Error + 'static>() {}

#[test]
fn the_error_crosses_threads_and_converts_into_anyhow() {
  assert_send_sync::<CopulaError>();
  let unset = Clayton::default().sample(8, &Deterministic::new(7));
  assert_eq!(unset.unwrap_err(), CopulaError::NotFitted);
  let into_anyhow: anyhow::Result<Array2<f64>> = Clayton::default()
    .sample(8, &Deterministic::new(7))
    .map_err(anyhow::Error::from);
  assert!(into_anyhow.is_err());
}

#[test]
fn an_invalid_parameter_names_itself_in_the_crate_form() {
  let e = CopulaError::InvalidParameter {
    name: "nu",
    value: 0.0,
    constraint: "nu > 0".into(),
  };
  assert_eq!(e.to_string(), "nu must satisfy `nu > 0`, got nu = 0.0");
}

#[test]
fn a_bivariate_fit_needs_two_observations() {
  let one = array![[0.5_f64, 0.5]];
  let short = CopulaError::InsufficientData { needed: 2, got: 1 };
  assert_eq!(
    short.to_string(),
    "too few observations: 1, at least 2 needed"
  );
  assert_eq!(Clayton::default().fit(one.view()).unwrap_err(), short);
  assert_eq!(Bb1::default().fit(one.view()).unwrap_err(), short);
  assert_eq!(Bb7::default().fit(one.view()).unwrap_err(), short);
}

#[test]
fn a_multivariate_fit_tells_too_few_dimensions_from_too_few_observations() {
  let mut gaussian = GaussianMultivariate::default();
  let one_column = gaussian
    .fit(Array2::from_elem((100, 1), 0.5).view())
    .unwrap_err();
  assert!(
    matches!(one_column, CopulaError::InvalidStructure(_)),
    "{one_column:?}"
  );
  assert_eq!(
    gaussian
      .fit(Array2::from_elem((1, 3), 0.5).view())
      .unwrap_err(),
    CopulaError::InsufficientData { needed: 2, got: 1 }
  );
  let vine = fit_vine(
    Array2::from_elem((100, 1), 0.5).view(),
    VineStructure::DVine,
    BivariateFamily::VINE_CANDIDATES,
    SelectionCriterion::Aic,
  );
  assert!(matches!(vine, Err(CopulaError::InvalidStructure(_))));
}

#[test]
fn an_out_of_domain_theta_names_its_bounds_and_only_a_real_exclusion_set() {
  assert_eq!(
    Clayton::try_new(-1.0).unwrap_err().to_string(),
    "theta must satisfy `0.0 <= theta < inf`, got theta = -1.0"
  );
  assert_eq!(
    GaussianCopula::try_new(1.0).unwrap_err(),
    CopulaError::InvalidParameter {
      name: "theta",
      value: 1.0,
      constraint: "-1.0 <= theta <= 1.0, theta not in [-1.0, 1.0]".into(),
    }
  );
}

#[test]
fn a_marginal_error_names_the_input_cell() {
  let x = array![[0.0, 0.3], [0.2, 1.25]];
  let err = Clayton::default().fit(x.view()).unwrap_err();
  assert_eq!(
    err.to_string(),
    "marginal values must lie in [0, 1]: column 1 holds 1.25 at row 1"
  );
}

#[track_caller]
pub(super) fn assert_range_error(err: CopulaError, row: usize, column: usize, value: f64) {
  let CopulaError::MarginalOutOfRange {
    row: i,
    column: j,
    value: x,
  } = err
  else {
    panic!("expected a marginal range error, got {err:?}");
  };
  assert_eq!((i, j, x.to_bits()), (row, column, value.to_bits()), "{err}");
}

#[test]
fn the_first_invalid_cell_is_in_logical_view_order() {
  let copula = Clayton::new(1.0);
  let rows = array![[0.2, 0.3, 1.5], [0.4, -2.0, 0.5]];
  assert_range_error(copula.pdf(rows.t()).unwrap_err(), 1, 1, -2.0);
  let reversed = rows.slice(s![..;-1, ..;-1]);
  assert_range_error(copula.cdf(reversed.t()).unwrap_err(), 0, 1, 1.5);
  let nan = f64::from_bits(0xfff8_0000_0000_0042);
  let raw = array![nan, 1.5, 0.3];
  let margin = raw.slice(s![..;-2]);
  assert_range_error(copula.check_marginal(margin).unwrap_err(), 1, 0, nan);
  assert_range_error(copula.generator(margin).unwrap_err(), 1, 0, nan);
  assert_range_error(
    copula.partial_derivative_scalar(0.5, -0.5).unwrap_err(),
    0,
    1,
    -0.5,
  );
}

#[test]
fn paired_series_check_the_first_argument_before_the_second() {
  let p = array![0.3, 0.4, 1.2];
  let v = array![f64::NAN, 0.4, 0.6];
  let copula = Clayton::new(1.0);
  for result in [
    copula.percent_point(p.view(), v.view()),
    copula.percent_point_numerical(p.view(), v.view()),
  ] {
    assert_range_error(result.unwrap_err(), 2, 0, 1.2);
  }
  assert_eq!(
    copula
      .percent_point(p.slice(s![1..]), v.view())
      .unwrap_err(),
    CopulaError::DimensionMismatch {
      expected: 2,
      got: 3
    }
  );

  let x = array![-4.0, 7.0, f64::NAN];
  for (a, row, column) in [(x.view(), 2, 0), (p.view(), 0, 1)] {
    let err = EmpiricalCopula2D::new(a, v.view()).unwrap_err();
    assert_eq!(
      err.to_string(),
      format!("column {column} holds NaN at row {row}")
    );
    assert_range_error(err, row, column, f64::NAN);
    let coupled = couple_marginals(a, v.view(), &copula, &Deterministic::new(1));
    assert_range_error(coupled.unwrap_err(), row, column, f64::NAN);
  }
}

#[test]
fn unset_models_reject_inputs_before_dimensions_or_range() {
  let x = array![[f64::NAN]];
  let nac = NestedArchimedean::unfitted(BivariateFamily::Clayton).unwrap();
  for model in [
    &nac as &dyn MultivariateExt,
    &GaussianMultivariate::default(),
    &TMultivariate::default(),
  ] {
    assert_eq!(model.check_fit(), Err(CopulaError::NotFitted));
    assert_eq!(model.check_input(x.view()), Err(CopulaError::NotFitted));
    assert_eq!(model.log_pdf(x.view()), Err(CopulaError::NotFitted));
    assert_eq!(model.cdf(x.view()), Err(CopulaError::NotFitted));
  }
}

#[test]
fn reordered_models_validate_data_columns_before_permuting() {
  let order = vec![2, 0, 1];
  let c = CVine::independence(3).unwrap().with_order(order.clone());
  let d = DVine::independence(3).unwrap().with_order(order.clone());
  let root = NacNode::leaf_group(1.0, order.clone());
  let nac = NestedArchimedean::new(BivariateFamily::Clayton, root, 3).unwrap();
  assert_eq!(nac.order(), order);
  for model in [
    &c as &dyn MultivariateExt,
    &d,
    &RVine::from_cvine(c.clone()),
    &RVine::from_dvine(d.clone()),
    &nac,
  ] {
    assert_eq!(model.check_fit(), Ok(()));
    assert_eq!(model.check_input(array![[0.0, 1.0, 0.2]].view()), Ok(()));
    let wrong = array![[0.1, f64::NAN]];
    assert_eq!(
      model.check_input(wrong.view()),
      Err(CopulaError::DimensionMismatch {
        expected: 3,
        got: 2
      })
    );
    let x = array![[0.3, 0.5, 0.2], [0.1, 1.5, -1.0]];
    assert_range_error(model.check_input(x.view()).unwrap_err(), 1, 1, 1.5);
    assert_range_error(model.cdf(x.view()).unwrap_err(), 1, 1, 1.5);
    assert_range_error(model.pdf(x.view()).unwrap_err(), 1, 1, 1.5);
  }
}

#[test]
fn independent_pair_uses_the_bivariate_method_names() {
  let pair = PairCopula::Independence;
  assert_eq!(pair.partial_derivative(0.25, 0.75), 0.25);
  assert_eq!(pair.percent_point(0.25, 0.75), 0.25);
  assert_eq!(pair.log_pdf(0.25, 0.75), 0.0);
  assert_eq!(pair.pdf(0.25, 0.75), 1.0);
}

#[test]
fn both_vines_check_the_entire_tree_shape_before_any_parameter() {
  let pairs = vec![
    vec![PairCopula::Gaussian { rho: 1.0 }, PairCopula::Independence],
    vec![],
  ];
  for err in [
    CVine::new(3, pairs.clone()).unwrap_err(),
    DVine::new(3, pairs).unwrap_err(),
  ] {
    assert_eq!(
      err,
      CopulaError::InvalidStructure("tree T_2 should have 1 edges, got 0".into())
    );
  }
}
