use super::calibrate::calibrate_ssvi;
use super::calibrate::fit_paired_slices;
use super::params::SsviParams;
use super::params::SsviSlice;
use super::surface::SsviSurface;
use crate::QuantError;
use crate::traits::CalibrationResult;

#[test]
fn ssvi_evaluation() {
  let p = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  assert!(p.satisfies_no_butterfly_condition());

  let theta = 0.04;
  let w0 = p.total_variance(0.0, theta);
  assert!(w0 > 0.0);
  assert!(
    (w0 - theta).abs() < 1e-10,
    "ATM total variance should equal theta: w0={w0}, theta={theta}"
  );
}

#[test]
fn ssvi_derivatives() {
  let p = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  let theta = 0.04;
  let k = 0.1;
  let h = 1e-5;

  let num_first = (p.total_variance(k + h, theta) - p.total_variance(k - h, theta)) / (2.0 * h);
  let num_second = (p.total_variance(k + h, theta) - 2.0 * p.total_variance(k, theta)
    + p.total_variance(k - h, theta))
    / (h * h);

  assert!(
    (p.w_prime_k(k, theta) - num_first).abs() < 1e-5,
    "w'(k) mismatch"
  );
  let rel_err = (p.w_double_prime_k(k, theta) - num_second).abs()
    / p.w_double_prime_k(k, theta).abs().max(1e-14);
  assert!(
    rel_err < 1e-3,
    "w''(k) mismatch: analytic={} numeric={} rel_err={}",
    p.w_double_prime_k(k, theta),
    num_second,
    rel_err
  );
}

#[test]
fn ssvi_calibration_exact() {
  let true_params = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  let thetas = [0.02, 0.04, 0.08];

  let slices: Vec<SsviSlice<f64>> = thetas
    .iter()
    .map(|&theta| {
      let ks: Vec<f64> = (-10..=10).map(|i| i as f64 * 0.1).collect();
      let ws: Vec<f64> = ks
        .iter()
        .map(|&k| true_params.total_variance(k, theta))
        .collect();
      SsviSlice {
        log_moneyness: ks,
        total_variance: ws,
        theta,
      }
    })
    .collect();

  let fit = calibrate_ssvi(&slices, None).unwrap();
  assert!(
    fit.converged && fit.message.as_deref() == Some("converged"),
    "{fit:?}"
  );
  let fitted = fit.params;

  assert!((fitted.rho - true_params.rho).abs() < 1e-3, "rho mismatch");
  assert!((fitted.eta - true_params.eta).abs() < 1e-3, "eta mismatch");
  assert!(
    (fitted.gamma - true_params.gamma).abs() < 1e-3,
    "gamma mismatch"
  );
}

#[test]
fn ssvi_surface_interpolation() {
  let params = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  let surface = SsviSurface::new(params, vec![0.02, 0.04, 0.08], vec![0.25, 0.50, 1.0]);

  let ks = vec![-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];
  assert!(surface.is_calendar_spread_free(&ks));
  assert!(surface.is_atm_calendar_spread_free());

  let iv = surface.implied_vol(0.0, 0.5);
  assert!(iv.is_finite() && iv > 0.0);

  let iv_interp = surface.implied_vol(0.0, 0.375);
  assert!(iv_interp.is_finite() && iv_interp > 0.0);
}

/// A non-monotonic θ_t fails both the ATM and the smile-wide calendar checks; a monotonic θ_t with
/// strong skew can still break calendar arbitrage off-ATM.
#[test]
fn calendar_spread_free_grid_catches_off_atm_violations() {
  let params = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  let surface_decreasing = SsviSurface::new(params, vec![0.04, 0.03, 0.02], vec![0.25, 0.50, 1.0]);
  let ks = vec![-1.0, 0.0, 1.0];
  assert!(!surface_decreasing.is_calendar_spread_free(&ks));
  assert!(!surface_decreasing.is_atm_calendar_spread_free());
}

/// An SSVI with `η = 2.5` breaks the calendar bound over these `θ`: the projection caps `η`, so
/// the returned fit is short of the stop and names the bound it was moved onto.
#[test]
fn a_fit_the_projection_moves_stops_at_that_parameters_bound() {
  let truth = SsviParams::<f64>::new(-0.3, 2.5, 0.5);
  let ks = (-6..=6).map(|i| i as f64 * 0.05).collect::<Vec<_>>();
  let slices = [0.02, 0.04, 0.08]
    .into_iter()
    .map(|theta| SsviSlice {
      log_moneyness: ks.clone(),
      total_variance: ks.iter().map(|&k| truth.total_variance(k, theta)).collect(),
      theta,
    })
    .collect::<Vec<_>>();
  let fit = calibrate_ssvi(&slices, None).unwrap();
  assert!(fit.params.eta < 1.0, "{fit:?}");
  let stop = fit.message.as_deref();
  assert!(
    !fit.converged && stop == Some("stopped at the bound of eta"),
    "{fit:?}"
  );
}

fn five_strikes(variance_count: usize) -> SsviSlice<f64> {
  let params = SsviParams::new(-0.3, 0.5, 0.5);
  let ks = vec![-0.2, -0.1, 0.0, 0.1, 0.2];
  let mut ws = ks
    .iter()
    .map(|&k| params.total_variance(k, 0.04))
    .collect::<Vec<_>>();
  ws.resize(variance_count, 123.0);
  SsviSlice::new(ks, ws, 0.04)
}

#[test]
fn ssvi_five_quotes_keep_an_exact_fit() {
  let fit = calibrate_ssvi(&[five_strikes(5)], None).unwrap();
  assert!(fit.converged, "{fit:?}");
  assert_eq!(fit.rmse(), 0.0);
}

#[test]
fn ssvi_rejects_missing_and_surplus_variances() {
  for count in [0, 4, 6] {
    assert_eq!(
      calibrate_ssvi(&[five_strikes(count)], None).unwrap_err(),
      QuantError::DimensionMismatch {
        what: "total variances in an SSVI slice",
        expected: 5,
        got: count,
      }
    );
  }
}

#[test]
fn ssvi_checks_each_slice_even_when_the_aggregate_counts_match() {
  let surplus = SsviSlice::new(vec![], vec![123.0], 0.04);
  let slices = [five_strikes(5), surplus, five_strikes(4)];
  assert!(matches!(
    calibrate_ssvi(&slices, None),
    Err(QuantError::DimensionMismatch {
      expected: 0,
      got: 1,
      ..
    })
  ));
}

#[test]
fn ssvi_empty_slices_have_no_residuals() {
  let empty = SsviSlice::new(Vec::<f64>::new(), vec![], 0.04);
  for slices in [vec![], vec![empty.clone()]] {
    assert!(!calibrate_ssvi(&slices, None).unwrap().converged);
  }
  let fit = calibrate_ssvi(&[empty, five_strikes(5)], None).unwrap();
  assert!(fit.converged, "{fit:?}");
  assert_eq!(fit.rmse(), 0.0);
}

fn non_finite_starts() -> impl Iterator<Item = (usize, SsviParams<f64>)> {
  [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
    .into_iter()
    .flat_map(|bad| {
      (0..3).map(move |axis| {
        let mut values = [-0.2, 0.8, 0.4];
        values[axis] = bad;
        (axis, SsviParams::new(values[0], values[1], values[2]))
      })
    })
}

#[test]
fn neither_ssvi_projection_repairs_a_non_finite_coordinate() {
  for (axis, start) in non_finite_starts() {
    let mut plain = start;
    plain.project();
    let mut ranged = start;
    ranged.project_with_theta_range(0.01);
    for p in [plain, ranged] {
      assert!(
        !p.has_valid_parameters() && !p.satisfies_no_butterfly_condition(),
        "{p:?}"
      );
      for (i, value) in [p.rho, p.eta, p.gamma].into_iter().enumerate() {
        if i == axis {
          assert!(value.is_nan(), "{start:?} became {p:?}");
        } else {
          assert_eq!(value, [start.rho, start.eta, start.gamma][i]);
        }
      }
    }
  }
}

#[test]
fn ssvi_projects_finite_coordinates_onto_the_same_bounds() {
  let mut lower = SsviParams::new(-2.0, -0.5, -0.1);
  lower.project();
  assert_eq!((lower.rho, lower.eta, lower.gamma), (-0.9999, 1e-8, 0.0));
  let mut upper = SsviParams::new(2.0, 3.0, 1.1);
  upper.project();
  assert_eq!(
    (upper.rho, upper.eta, upper.gamma),
    (0.9999, 2.0 / 1.9999, 1.0)
  );
  let mut ranged = SsviParams::new(-0.25, 3.0, 1.0);
  ranged.project_with_theta_range(0.125);
  assert_eq!((ranged.rho, ranged.eta, ranged.gamma), (-0.25, 0.4, 1.0));
  assert!(
    lower.has_valid_parameters() && upper.has_valid_parameters() && ranged.has_valid_parameters()
  );
}

#[test]
fn ssvi_checks_the_parameter_domain_before_the_butterfly_bound() {
  for (rho, eta, gamma) in [
    (-1.0, 0.5, 0.5),
    (1.0, 0.5, 0.5),
    (0.0, 0.0, 0.5),
    (0.0, 0.5, -0.1),
    (0.0, 0.5, 1.1),
  ] {
    let p = SsviParams::new(rho, eta, gamma);
    assert!(
      !p.has_valid_parameters() && !p.satisfies_no_butterfly_condition(),
      "{p:?}"
    );
  }
}

#[test]
fn a_non_finite_start_cannot_fit_a_flat_ssvi_slice() {
  let slices = [SsviSlice::new(vec![-0.2, 0.0, 0.2], vec![0.04; 3], 0.04)];
  for (axis, start) in non_finite_starts() {
    let name = ["rho", "eta", "gamma"][axis];
    let error = calibrate_ssvi(&slices, Some(start)).unwrap_err();
    assert!(
      matches!(&error, QuantError::InvalidInput { what: "start", reason } if reason.starts_with(name)),
      "{error}"
    );
    let fit = fit_paired_slices(&slices, Some(start));
    assert!(
      !fit.converged && fit.rmse().is_nan(),
      "{start:?} became {fit:?}"
    );
    assert!([fit.params.rho, fit.params.eta, fit.params.gamma][axis].is_nan());
  }
}

#[test]
fn ssvi_calendar_checks_all_knots_even_without_an_adjacent_pair() {
  let p = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  for ts in [
    [1.0, 1.0],
    [1.0, 0.5],
    [1.0, f64::INFINITY],
    [f64::NAN, 2.0],
  ] {
    let surface = SsviSurface::new(p, vec![0.04, 0.08], ts.to_vec());
    assert!(!surface.is_atm_calendar_spread_free());
    assert!(!surface.is_calendar_spread_free(&[0.0]));
  }
  let mut s = SsviSurface::new(p, vec![0.04], vec![1.0]);
  assert!(s.is_calendar_spread_free(&[0.0]));
  assert!(!s.is_calendar_spread_free(&[0.0, f64::NAN]));
  s.params.rho = f64::NAN;
  assert!(s.is_atm_calendar_spread_free());
  assert!(!s.is_calendar_spread_free(&[0.0]));
  s.params = p;
  s.thetas[0] = f64::NAN;
  assert!(!s.is_atm_calendar_spread_free());
  s.thetas.clear();
  assert!(!s.is_calendar_spread_free(&[0.0]));
}

#[test]
fn ssvi_invalid_maturities_do_not_enter_the_interpolation_search() {
  let params = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  assert!(params.implied_vol(0.0, 0.04, f64::INFINITY).is_nan());
  let empty = SsviSurface::new(params, Vec::new(), Vec::new());
  assert!(empty.local_vol(0.0, 1.0).is_nan());
  for s in [
    SsviSurface::new(params, vec![0.04], vec![1.0]),
    SsviSurface::new(params, vec![0.04, 0.08], vec![1.0, 2.0]),
  ] {
    for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
      assert!(s.total_variance(0.0, t).is_nan());
      assert!(s.implied_vol(0.0, t).is_nan());
      assert!(s.local_var(0.0, t).is_nan());
      assert!(s.local_vol(0.0, t).is_nan());
      assert!(s.local_vol_surface(&[0.0], &[t])[[0, 0]].is_nan());
    }
    assert_eq!(s.total_variance(0.0, 1.0), 0.04);
    assert_eq!(s.implied_vol(0.0, 1.0), 0.2);
  }
}

#[test]
fn ssvi_local_variance_uses_the_derivative_of_the_same_term_structure() {
  use crate::vol_surface::arbitrage::butterfly_density_at;

  let p = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
  let s = SsviSurface::new(p, vec![0.04, 0.08, 0.10], vec![1.0, 2.0, 4.0]);
  let h = 1e-5;
  for k in [-0.25, 0.0, 0.15] {
    for t in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0] {
      // Use the interior slope at the two ends and the left slope at an interior knot.
      let (a, b) = if t == 1.0 {
        (t, t + h)
      } else if t == 2.0 || t == 4.0 {
        (t - h, t)
      } else {
        (t - h, t + h)
      };
      let dw = (s.total_variance(k, b) - s.total_variance(k, a)) / (b - a);
      let theta = s.total_variance(0.0, t);
      let g = butterfly_density_at(
        k,
        s.total_variance(k, t),
        p.w_prime_k(k, theta),
        p.w_double_prime_k(k, theta),
      );
      assert!((s.local_var(k, t) * g - dw).abs() < 1e-7, "k={k}, t={t}");
    }
  }
  for t in [0.5, 5.0] {
    assert_eq!(s.local_var(0.0, t), 0.0);
    assert_eq!(s.local_vol(0.0, t), 0.0);
  }
  let flat = SsviSurface::new(p, vec![0.04, 0.04], vec![1.0, 2.0]);
  assert_eq!(flat.local_vol(0.0, 1.5), 0.0);
  let single = SsviSurface::new(p, vec![0.04], vec![1.0]);
  assert_eq!(single.local_vol(0.0, 1.0), 0.0);
  assert!(single.local_vol(f64::NAN, 1.0).is_nan());
}

#[test]
fn flat_ssvi_tails_do_not_require_a_representable_phi_derivative() {
  let small = SsviSurface::new(
    SsviParams::<f64>::new(0.0, 1.0, 0.5),
    vec![1e-250],
    vec![1.0],
  );
  let small32 = SsviSurface::new(
    SsviParams::<f32>::new(0.0, 1.0, 0.5),
    vec![1e-30],
    vec![1.0],
  );
  for t in [0.5, 2.0] {
    assert_eq!(small.local_var(0.0, t), 0.0);
    assert_eq!(small32.local_var(0.0, t as f32), 0.0);
  }
}

#[test]
fn the_ssvi_eta_cap_alone_does_not_certify_short_maturities() {
  use crate::vol_surface::arbitrage::check_butterfly_ssvi;

  let mut p = SsviParams::<f64>::new(0.0, 1.0, 1.0);
  p.project();
  assert_eq!(p.gamma, 1.0);
  let (free, g) = check_butterfly_ssvi(&p, 0.04, &[0.2]);
  assert!(!free && g < -0.10);
  assert!(!p.satisfies_no_butterfly_condition());
  assert!(check_butterfly_ssvi(&p, 0.04, &[0.0]).0);
  for gamma in [0.0, 0.4, 0.5] {
    assert!(SsviParams::new(0.0, 2.0, gamma).satisfies_no_butterfly_condition());
  }
}
