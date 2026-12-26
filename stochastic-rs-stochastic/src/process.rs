//! Brownian, fractional and stable motions, point processes and subordinators.
//!
pub mod bm;
pub mod brownian_bridge;
pub mod cbms;
pub mod ccustom;
pub mod cfbms;
pub mod cpoisson;
pub mod customjt;
pub mod fbm;
pub mod hawkes;
pub mod lfsm;
pub mod multivariate_hawkes;
pub mod poisson;
pub mod subordinator;

use ndarray::Array1;

/// Arrival times, the running sum of the jumps and the jump sizes.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CompoundPaths<T> {
  /// Ordered jump times on the simulated clock.
  pub arrivals: Array1<T>,
  /// Running sum of the realized jump sizes.
  pub cumulative: Array1<T>,
  /// Individual jump sizes in arrival order.
  pub jumps: Array1<T>,
}

impl<T> From<[Array1<T>; 3]> for CompoundPaths<T> {
  fn from([arrivals, cumulative, jumps]: [Array1<T>; 3]) -> Self {
    Self {
      arrivals,
      cumulative,
      jumps,
    }
  }
}
