//! Low-discrepancy point sets: Sobol on the full Joe–Kuo table with Owen-type scrambling, and
//! Halton.

pub mod halton;
pub mod sobol;

pub use halton::HaltonSeq;
pub use sobol::MAX_DIMENSIONS;
pub use sobol::SobolSeq;

fn check_block(offset: usize, len: usize, dims: usize) {
  assert!(
    len.is_multiple_of(dims),
    "the buffer must hold whole points"
  );
  offset
    .checked_add(len / dims)
    .expect("point index overflow");
}

#[cfg(test)]
mod tests;
