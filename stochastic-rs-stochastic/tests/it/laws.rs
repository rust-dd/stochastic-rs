//! Every process against the closed form its own source states, so a sampler wrong on both host
//! and device fails. Each case compares a per-path statistic's mean through its standard error.

mod autoregressive;
mod bounded;
mod common;
mod diffusion;
mod inventory;
mod levy;
mod noise;
mod short_rate;
mod tempered_stable;
mod time_changed;
