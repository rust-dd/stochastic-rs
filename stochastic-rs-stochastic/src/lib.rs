#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(
  docsrs,
  doc(auto_cfg(hide(metal_backend, accelerate_backend, device_backend)))
)]
#![doc = include_str!("../README.md")]
// Deny, not rustdoc's default warn, so a broken link fails the build.
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(clippy::exhaustive_structs)]
#![warn(missing_docs)]
#![allow(clippy::type_complexity)]
#![allow(
  clippy::too_many_arguments,
  reason = "a constructor takes its model's parameters by position, and a launch its buffers"
)]
// Numerical-loop indices are kept as-is; iterator chains hurt readability
// in matrix/path index code where i, j, k carry mathematical meaning.
#![allow(clippy::needless_range_loop)]
// A family's step expands one macro level per binding, and family 115 binds 86.
#![recursion_limit = "256"]

#[macro_use]
mod macros;
#[cfg(doctest)]
mod doctest_seals;
mod linalg;

pub mod traits;

pub use crate::device::Backend;
pub use crate::device::Cpu;
pub use crate::device::FgnBackend;
pub use crate::device::SheetBackend;
pub use crate::traits::ProcessExt;

pub mod autoregressive;
pub(crate) mod buffer;
pub mod correlation;
pub mod device;
pub mod diffusion;
pub mod euler;
pub mod glossary;
pub mod interest;
pub mod isonormal;
pub mod ito;
pub mod jump;
pub mod malliavin;
pub mod mc;
pub mod noise;
pub mod numerics;
pub mod params;
pub(crate) mod precondition;
pub mod process;
#[cfg(feature = "python")]
#[doc(hidden)]
pub mod python_device;
#[cfg(feature = "python")]
mod python_gc;
#[cfg(feature = "python")]
mod python_kernel;
#[cfg(feature = "python")]
#[doc(hidden)]
pub mod python_params;
#[cfg(feature = "python")]
mod python_paths;
pub mod rough;
pub mod sde;
pub mod sheet;
pub mod volatility;
pub mod volterra;
