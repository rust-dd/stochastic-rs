//! The `rough/` slice of the reproducibility guard, `../reproducibility_all_processes.rs`.

use stochastic_rs_stochastic::rough::LiftedHeston;
use stochastic_rs_stochastic::rough::rl_bs::RlBlackScholes;
use stochastic_rs_stochastic::rough::rl_fbm::RlFbm;
use stochastic_rs_stochastic::rough::rl_fou::RlFou;
use stochastic_rs_stochastic::rough::rl_heston::RlHeston;

use super::common::N;
use super::common::guard;

guard!(lifted_heston, "LiftedHeston", |s| LiftedHeston::new(
  0.1,
  100.0,
  0.04,
  1.5,
  0.04,
  0.3,
  -0.6,
  0.0,
  N,
  Some(1.0),
  20,
  2.5,
  s
));

guard!(rl_black_scholes, "RlBlackScholes", |s| {
  RlBlackScholes::new(0.1, 100.0, 0.02, 0.2, N, Some(1.0), None, s)
});

guard!(rl_fbm, "RlFbm", |s| RlFbm::new(0.1, N, Some(1.0), None, s));

guard!(rl_fou, "RlFou", |s| RlFou::new(
  0.1,
  1.0,
  0.0,
  0.3,
  N,
  Some(0.0),
  Some(1.0),
  None,
  s
));

guard!(rl_heston, "RlHeston", |s| RlHeston::new(
  0.1,
  100.0,
  0.04,
  1.5,
  0.04,
  0.3,
  -0.6,
  0.0,
  N,
  Some(1.0),
  None,
  s
));
