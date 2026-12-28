//! The `sheet/` slice of the reproducibility guard: one process type.

use stochastic_rs_stochastic::sheet::fbs::Fbs;

use super::common::check_stream;
use super::common::guard;

guard!(fbs, "Fbs", |s| Fbs::new(0.7, 8, 8, 0.5, s));

#[test]
fn fbs_odd_grid_f32_stream() {
  check_stream::<f32, _>(
    |s| Fbs::new(0.7, 9, 7, 0.5, s),
    |process| process.seed(),
    |m| m.min(64),
  );
}
