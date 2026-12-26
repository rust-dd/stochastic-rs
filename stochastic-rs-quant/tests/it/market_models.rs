use ndarray::array;
use stochastic_rs_quant::bonds::HullWhite;
use stochastic_rs_quant::calibration::BlackKarasinskiParams;
use stochastic_rs_quant::calibration::G2ppParams;
use stochastic_rs_quant::calibration::HscmParams;
use stochastic_rs_quant::calibration::HullWhiteParams;
use stochastic_rs_quant::curves::DiscountCurve;
use stochastic_rs_quant::curves::InterpolationMethod;
use stochastic_rs_quant::lattice::BlackKarasinskiTree;
use stochastic_rs_quant::lattice::BlackKarasinskiTreeModel;
use stochastic_rs_quant::lattice::CurveFittedHullWhiteModel;
use stochastic_rs_quant::lattice::CurveFittedHullWhiteTree;
use stochastic_rs_quant::lattice::G2ppTree;
use stochastic_rs_quant::lattice::G2ppTreeModel;
use stochastic_rs_quant::lattice::HullWhiteTree;
use stochastic_rs_quant::lattice::HullWhiteTreeModel;
use stochastic_rs_quant::lattice::OneFactorShortRateModel;
use stochastic_rs_quant::lattice::TrinomialTree;
use stochastic_rs_quant::traits::ShortRatePricer;
use stochastic_rs_quant::vol_surface::ImpliedVolSurface;

fn curve(rate: f64) -> DiscountCurve<f64> {
  DiscountCurve::from_zero_rates(
    array![0.5, 1.0, 5.0].view(),
    array![rate, rate + 0.005, rate + 0.01].view(),
    InterpolationMethod::LinearOnZeroRates,
  )
}

fn same_lattice(actual: &TrinomialTree<f64>, expected: &TrinomialTree<f64>) {
  assert_eq!(actual.dt, expected.dt);
  assert_eq!(actual.states(), expected.states());
  assert_eq!(actual.branches().len(), expected.branches().len());
  for (left, right) in actual.branches().iter().zip(expected.branches()) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right) {
      assert_eq!(a.center_index, b.center_index);
      assert_eq!(a.probabilities(), b.probabilities());
    }
  }
}

#[test]
fn hscm_start_uses_the_optimizer_order() {
  let start = [2.0, 0.05, 0.3, 0.04, 5.0, -0.5, 0.2, -0.7, 0.35];
  let p = HscmParams::new(start);
  assert_eq!(
    [
      p.kappa_v, p.theta_v, p.sigma_v, p.v0, p.kappa_r, p.mu_r, p.sigma_r, p.rho0, p.rho2
    ],
    start
  );
}

#[test]
fn a_new_bond_curve_replaces_the_whole_pinned_projection() {
  let curve = curve(0.03);
  let fixed = HullWhite::from_projection(0.5, 0.01, 0.0, 1.0, 0.9, 0.05, 1.0);
  assert!(fixed.curve().is_none());
  let updated = fixed
    .with_curve(&curve)
    .with_alpha(0.2)
    .with_sigma(0.02)
    .with_t(0.75)
    .with_pinned_tau(1.5);
  let fresh = HullWhite::from_curve(&curve, 0.2, 0.02, 0.75, 1.5);
  assert_eq!(updated.p0_at_t(), fresh.p0_at_t());
  assert_eq!(updated.p0_at_maturity(), fresh.p0_at_maturity());
  assert_eq!(updated.f0_at_t(), fresh.f0_at_t());
  assert_eq!(
    updated.zero_coupon_price(0.03, 2.0),
    fresh.zero_coupon_price(0.03, 2.0)
  );
  let pinned = HullWhite::from_projection(
    updated.alpha(),
    updated.sigma(),
    updated.t(),
    updated.p0_at_t(),
    updated.p0_at_maturity(),
    updated.f0_at_t(),
    updated.pinned_tau(),
  );
  assert_eq!(
    pinned.zero_coupon_price(0.03, 1.5),
    fresh.zero_coupon_price(0.03, 1.5)
  );
}

#[test]
fn changing_factor_dynamics_and_grid_rebuilds_every_branch() {
  let hw = |s| HullWhiteTreeModel::new(HullWhiteParams::new(0.3, s, 0.02, 0.05));
  let changed = HullWhiteTree::new(hw(0.01), 1.0, 4)
    .with_model(hw(0.015))
    .with_steps(7)
    .with_horizon(2.0);
  let fresh = HullWhiteTree::new(hw(0.015), 2.0, 7);
  same_lattice(changed.tree(), fresh.tree());
  assert_eq!(
    changed.zero_coupon_bond_price(),
    fresh.zero_coupon_bond_price()
  );

  let bk = |a| BlackKarasinskiTreeModel::new(BlackKarasinskiParams::new(a, 0.15, 0.03, 0.05));
  let changed = BlackKarasinskiTree::new(bk(0.1), 2.0, 6)
    .with_steps(5)
    .with_horizon(3.0)
    .with_model(bk(0.5));
  let fresh = BlackKarasinskiTree::new(bk(0.5), 3.0, 5);
  same_lattice(changed.tree(), fresh.tree());
  assert_eq!(
    changed.zero_coupon_bond_price(),
    fresh.zero_coupon_bond_price()
  );

  let g2 = |a, b| G2ppTreeModel::new(0.0, 0.0, G2ppParams::new(a, b, 0.01, 0.03, -0.2, 0.04));
  let changed = G2ppTree::new(g2(0.1, 0.2), 1.0, 6)
    .with_horizon(2.0)
    .with_model(g2(0.2, 0.3))
    .with_steps(8);
  let fresh = G2ppTree::new(g2(0.2, 0.3), 2.0, 8);
  same_lattice(changed.x_tree(), fresh.x_tree());
  same_lattice(changed.y_tree(), fresh.y_tree());
  assert_eq!(changed.dt(), fresh.dt());
  assert_eq!(
    changed.zero_coupon_bond_price(),
    fresh.zero_coupon_bond_price()
  );
}

#[test]
fn the_shift_schedule_is_refitted_at_every_grid_or_curve_change() {
  let replacement = curve(0.04);
  let tree =
    CurveFittedHullWhiteTree::new(0.1, 0.01, &curve(0.02), 1.0, 4).with_curve(&replacement);
  let check = |tree: &CurveFittedHullWhiteTree<f64>, a, sigma, horizon, steps| {
    let fresh = CurveFittedHullWhiteTree::new(a, sigma, &replacement, horizon, steps);
    same_lattice(tree.tree(), fresh.tree());
    assert_eq!(tree.model().alpha(), fresh.model().alpha());
    assert_eq!(tree.model().dt(), fresh.model().dt());
    assert_eq!(
      tree.zero_coupon_bond_price(),
      fresh.zero_coupon_bond_price()
    );
  };
  check(&tree, 0.1, 0.01, 1.0, 4);
  let tree = tree.with_mean_reversion(0.3);
  check(&tree, 0.3, 0.01, 1.0, 4);
  let tree = tree.with_sigma(0.02);
  check(&tree, 0.3, 0.02, 1.0, 4);
  let tree = tree.with_horizon(1.5);
  check(&tree, 0.3, 0.02, 1.5, 4);
  let tree = tree.with_steps(6);
  check(&tree, 0.3, 0.02, 1.5, 6);
  let model = tree.into_model();
  let supplied = CurveFittedHullWhiteModel::from_schedule(0.3, 0.02, array![0.05], 1.0)
    .with_schedule(model.alpha().clone(), model.dt());
  assert_eq!(supplied.short_rate(0.5, 0.01), model.short_rate(0.5, 0.01));
}

#[test]
fn grid_changes_update_log_moneyness_and_total_variance() {
  let vols = array![[0.22, 0.18], [0.23, 0.19]];
  let surface = ImpliedVolSurface::from_iv_grid(
    vec![90.0, 110.0],
    vec![0.5, 1.0],
    vec![101.0, 102.0],
    vols.clone(),
  );
  let surface = surface
    .with_strikes(vec![95.0, 115.0])
    .with_forwards(vec![103.0, 104.0]);
  let fresh =
    ImpliedVolSurface::from_iv_grid(vec![95.0, 115.0], vec![0.5, 1.0], vec![103.0, 104.0], vols);
  assert_eq!(surface.log_moneyness(), fresh.log_moneyness());
  let surface = surface.with_maturities(vec![1.0, 2.0]);
  let fresh = ImpliedVolSurface::from_iv_grid(
    vec![95.0, 115.0],
    vec![1.0, 2.0],
    vec![103.0, 104.0],
    fresh.ivs().clone(),
  );
  assert_eq!(surface.total_variance(), fresh.total_variance());
  let changed = surface.with_ivs(array![[0.25, 0.15], [0.24, f64::NAN]]);
  assert_eq!(changed.total_variance()[[0, 0]], 0.0625);
  assert!(changed.total_variance()[[1, 1]].is_nan());
  assert_eq!(changed.log_moneyness(), fresh.log_moneyness());
}
