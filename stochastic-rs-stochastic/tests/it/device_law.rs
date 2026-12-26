//! Every process the Euler engine serves, checked against its CPU sampler's law: host and device
//! draw different streams, so a terminal statistic over thousands of paths is what can agree.

#![cfg(device_backend)]

mod boundaries;
mod bounded;
mod coefficients;
mod common;
mod conditional_variance;
mod counts;
mod curves;
mod fractional;
mod gaussian;
mod jumps;
mod levy;
mod memory;
mod negative_start;
mod rows;
mod seed;
mod series;
mod sheet;
mod stable;
mod systems;
mod truncation;
