//! Rust-compiled Euler paths with device-resident fractional increments.

mod context;
mod launch;
mod sampling;

pub(crate) use context::release;
use launch::launch_paths;
use metal_oxide::Buffer;

use crate::device::DeviceError;

type Result<T> = std::result::Result<T, DeviceError>;

enum Increments<'a> {
  Drawn,
  /// `streams` adjacent rows of `row` increments per path.
  Device {
    buffer: &'a Buffer<f32>,
    streams: u32,
    row: usize,
  },
}
