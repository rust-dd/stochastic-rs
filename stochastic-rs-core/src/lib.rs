#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc = include_str!("../README.md")]
// A broken intra-doc link fails the build instead of warning.
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(clippy::exhaustive_structs)]
#![warn(missing_docs)]
#[cfg(doctest)]
mod doctest_seals;
#[cfg(feature = "python")]
#[doc(hidden)]
pub mod python;
pub mod simd_rng;
#[cfg(feature = "unstable-dual-stream-rng")]
pub mod simd_rng_dual;
