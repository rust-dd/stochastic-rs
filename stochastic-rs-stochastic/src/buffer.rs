//! The one home of the `uninit → write-all → assume_init` pattern; zeroing costs 3.5–6% of a call.
//! Crate-private, because `fill` must write every element and only the crate's call sites do:
//!
//! ```compile_fail,E0603
//! use stochastic_rs_stochastic::buffer::array1_from_fill;
//! ```

use std::mem::MaybeUninit;

use ndarray::Array1;
use rayon::prelude::*;

use crate::traits::FloatExt;

/// Allocates an `Array1<T>` without zeroing; `fill` receives the whole buffer and must write
/// every element.
pub(crate) fn array1_from_fill<T: FloatExt>(n: usize, fill: impl FnOnce(&mut [T])) -> Array1<T> {
  let mut arr = Array1::<T>::uninit(n);
  // SAFETY: FloatExt elements are plain floats — no invalid bit patterns, no
  // drop glue — and `fill` writes all `n` elements before `assume_init`.
  let slice = unsafe { std::slice::from_raw_parts_mut(arr.as_mut_ptr() as *mut T, n) };
  fill(slice);
  unsafe { arr.assume_init() }
}

// A failed draw or panic must also drop the prefixes written by the other workers.
struct Prefix<'a, T> {
  slots: &'a mut [MaybeUninit<T>],
  written: usize,
}

impl<T> Drop for Prefix<'_, T> {
  fn drop(&mut self) {
    for slot in &mut self.slots[..self.written] {
      // SAFETY: written advances only after the slot is initialised. Each prefix is disjoint.
      unsafe { slot.assume_init_drop() };
    }
  }
}

/// One allocation for the results in chunk order, with no intermediate vectors of paths.
pub(crate) fn try_collect_chunks<S: Send, T: Send, E: Send, F: FnMut() -> Result<T, E>>(
  chunks: Vec<(S, usize)>,
  len: usize,
  start: impl Fn(S) -> F + Sync,
) -> Result<Vec<T>, E> {
  let mut out = Vec::with_capacity(len);
  let mut rest = &mut out.spare_capacity_mut()[..len];
  let mut prefixes = Vec::with_capacity(chunks.len());
  for &(_, count) in &chunks {
    let (slots, tail) = rest.split_at_mut(count);
    prefixes.push(Prefix { slots, written: 0 });
    rest = tail;
  }
  assert!(rest.is_empty());
  chunks
    .into_par_iter()
    .zip_eq(prefixes.par_iter_mut())
    .try_for_each(|((sampler, _), prefix)| {
      let mut next = start(sampler);
      for slot in prefix.slots.iter_mut() {
        slot.write(next()?);
        prefix.written += 1;
      }
      Ok(())
    })?;
  assert!(prefixes.iter().all(|p| p.written == p.slots.len()));
  for prefix in &mut prefixes {
    prefix.written = 0;
  }
  drop(prefixes);
  // SAFETY: all disjoint slices covering exactly len slots completed, and ownership passes to out.
  unsafe { out.set_len(len) };
  Ok(out)
}

#[cfg(test)]
mod tests {
  use std::sync::Arc;

  use super::*;

  #[test]
  fn chunk_collection_drops_completed_and_partial_results() {
    let sentinel = Arc::new(());
    let collect = |panic_on_failure: bool| {
      let value = &sentinel;
      try_collect_chunks(vec![(0, 5), (1, 4), (2, 6)], 15, |chunk| {
        let mut i = 0;
        move || {
          if chunk == 1 && i == 2 {
            assert!(!panic_on_failure, "draw failed");
            return Err((chunk, i));
          }
          i += 1;
          Ok(Arc::clone(value))
        }
      })
    };
    assert_eq!(collect(false).unwrap_err(), (1, 2));
    assert_eq!(Arc::strong_count(&sentinel), 1);
    assert!(std::panic::catch_unwind(|| collect(true)).is_err());
    assert_eq!(Arc::strong_count(&sentinel), 1);
  }

  #[test]
  fn chunk_collection_handles_zero_sized_results_and_empty_chunks() {
    let units = try_collect_chunks(vec![((), 2), ((), 0), ((), 3)], 5, |()| || Ok::<_, ()>(()));
    assert_eq!(units.unwrap().len(), 5);
  }

  #[test]
  fn array1_from_fill_writes_every_element() {
    let a = array1_from_fill(7usize, |out: &mut [f64]| {
      for (i, x) in out.iter_mut().enumerate() {
        *x = i as f64;
      }
    });
    assert_eq!(a.len(), 7);
    for i in 0..7 {
      assert_eq!(a[i], i as f64);
    }
  }

  #[test]
  fn array1_from_fill_zero_len() {
    let a = array1_from_fill(0usize, |_: &mut [f64]| {});
    assert!(a.is_empty());
  }
}
