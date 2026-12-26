//! Every concrete `ProcessExt` implementor under a `Deterministic` seed: fresh instances agree to
//! the bit, another seed differs, `sample_par` ignores the pool size. A new type adds a `guard!`.

mod common;

mod autoregressive;
mod correlation;
mod diffusion;
mod interest;
mod jump;
mod noise;
mod process;
mod rough;
mod sheet;
mod volatility;
mod volterra;
