//! Riemann–Liouville processes and lifted Heston on a finite set of mean-reverting factors.
//!
//! $$
//! X_t = X_0 + \frac{1}{\Gamma(H+1/2)}\int_0^t (t-s)^{H-1/2} f(X_s)\\,ds
//!          + \frac{1}{\Gamma(H+1/2)}\int_0^t (t-s)^{H-1/2} g(X_s)\\,dW_s
//! $$
//!
//! The Gaussian lifts use Gauss–Laguerre quadrature. [`RlHeston`] averages older cells on a
//! log-rate grid. Both use about $\log N$ factors without storing the full history.
//!
//! $$
//! \Gamma(1/2-H)\\, t^{H-1/2} \approx \sum_{l=1}^{N\'} w_l\\, e^{-x_l t},
//! $$
//!
//! Reference: Bilokon & Wong (2026), J. Appl. Probab., doi:10.1017/jpr.2025.10071
//! Reference: Ma & Wu (2021), Quant. Finance 22(3), 447–462, DOI 10.1080/14697688.2021.1970213
//! Reference: Abi Jaber & El Euch (2018), arXiv:1801.10359
pub mod kernel;
pub mod lifted_heston;
mod markov_lift;
pub mod rl_bs;
pub mod rl_fbm;
pub mod rl_fou;
pub mod rl_heston;

pub use kernel::RlKernel;
pub use lifted_heston::LiftedHeston;
pub use markov_lift::MarkovLift;
pub use rl_bs::RlBlackScholes;
pub use rl_fbm::RlFbm;
pub use rl_fou::RlFou;
pub use rl_heston::RlHeston;

/// [`MarkovLift`] has one path, `rough::MarkovLift`.
///
/// ```compile_fail,E0603
/// use stochastic_rs_stochastic::rough::markov_lift::MarkovLift;
/// ```
///
/// ```compile_fail,E0432
/// use stochastic_rs_stochastic::numerics::MarkovLift;
/// ```
#[cfg(doctest)]
pub struct MarkovLiftHasOnePath;
