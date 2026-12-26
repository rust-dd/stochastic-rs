#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc = include_str!("../README.md")]
#![deny(clippy::exhaustive_structs)]
#![warn(missing_docs)]

// Their types appear in the public API; the re-exports name the versions callers must match.
pub use jiff;
pub use ndarray;
pub use num_complex;
pub use num_traits;
pub use rand;
#[cfg(feature = "ai")]
pub use stochastic_rs_ai as ai;
pub use stochastic_rs_copulas as copulas;
pub use stochastic_rs_core::simd_rng;
pub use stochastic_rs_distributions as distributions;
pub use stochastic_rs_quant as quant;
pub use stochastic_rs_stats as stats;
pub use stochastic_rs_stochastic as stochastic;
pub mod traits;

/// The canonical traits (`ProcessExt`, `ModelPricer`, …) and option enums in one import; keep its
/// 27 items in 6 groups in step with `CLAUDE.md` and `website/content/docs/concepts/prelude.mdx`.
///
/// ```
/// use stochastic_rs::prelude::*;
/// use stochastic_rs::simd_rng::Unseeded;
///
/// let bm = stochastic_rs::stochastic::process::bm::Bm::new(1000, Some(1.0), Unseeded);
/// let path = bm.sample();
/// ```
pub mod prelude {
  pub use stochastic_rs_distributions::Seeded;
  pub use stochastic_rs_quant::Moneyness;
  pub use stochastic_rs_quant::OptionStyle;
  pub use stochastic_rs_quant::OptionType;

  pub use crate::traits::Backend;
  pub use crate::traits::BivariateExt;
  pub use crate::traits::CalibrationResult;
  pub use crate::traits::Calibrator;
  pub use crate::traits::Cpu;
  pub use crate::traits::DiffusionModel;
  pub use crate::traits::DistributionExt;
  pub use crate::traits::DistributionSampler;
  pub use crate::traits::FloatExt;
  pub use crate::traits::FractalDimEstimator;
  pub use crate::traits::HurstEstimator;
  pub use crate::traits::HypothesisTest;
  pub use crate::traits::ModelPricer;
  pub use crate::traits::MultivariateExt;
  pub use crate::traits::ProcessExt;
  pub use crate::traits::RealExt;
  pub use crate::traits::SimdDistribution;
  pub use crate::traits::SimdFloatExt;
  pub use crate::traits::SimdKernel;
  pub use crate::traits::TailDependence;
  pub use crate::traits::TimeExt;
  pub use crate::traits::ToModel;
  pub use crate::traits::VolterraKernel;
}
