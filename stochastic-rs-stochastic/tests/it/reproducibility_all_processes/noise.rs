//! The `noise/` slice of the reproducibility guard; `Cfgns` and `Fgn` are built on the default
//! `Cpu` backend, their only inherent `new()`.

use stochastic_rs_stochastic::noise::cfgns::Cfgns;
use stochastic_rs_stochastic::noise::cgns::Cgns;
use stochastic_rs_stochastic::noise::fgn::Fgn;
use stochastic_rs_stochastic::noise::gn::Gn;
use stochastic_rs_stochastic::noise::mcgns::Mcgns;
use stochastic_rs_stochastic::noise::wn::Wn;

use super::common::N;
use super::common::check_stream;
use super::common::guard;

guard!(cfgns, "Cfgns", |s| Cfgns::new(0.7, 0.3, N, Some(1.0), s));
guard!(cgns, "Cgns", |s| Cgns::new(0.3, N, Some(1.0), s));
guard!(fgn, "Fgn", |s| Fgn::new(0.7, N, Some(1.0), s));
guard!(gn, "Gn", |s| Gn::new(N, Some(1.0), s));
guard!(wn, "Wn", |s| Wn::new(N, Some(0.0), Some(1.0), s));
guard!(mcgns, "Mcgns", |s| Mcgns::new(
  ndarray::array![[1.0, 0.3, -0.2], [0.3, 1.0, 0.1], [-0.2, 0.1, 1.0]],
  N,
  Some(1.0),
  s
));

#[test]
fn fgn_odd_grid_f32_stream() {
  check_stream::<f32, _>(
    |s| Fgn::new(0.7, 33, Some(1.0), s),
    |process| process.seed(),
    std::convert::identity,
  );
}
