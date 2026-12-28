//! Each factor owns a stream. Row order is component first, then factor.

use super::*;
use crate::buffer::try_collect_chunks;
use crate::traits::PathSampler;
use crate::traits::process::{chunk_count, chunk_lens};

#[doc(hidden)]
pub trait FactorBackend<T: FloatExt>: Backend {
  fn map_factors<const D: usize, P, R: Send>(
    &self,
    factors: &[P],
    n: usize,
    m: usize,
    f: impl Fn(&Array2<T>) -> R + Sync,
  ) -> Result<Vec<R>, DeviceError>
  where
    P: EulerSystem<T, D, Output = [Array1<T>; D]>,
  {
    let count = factors.len();
    let chunks = chunk_count(m);
    let mut groups = chunk_lens(m, chunks)
      .map(|len| (Vec::with_capacity(count), len))
      .collect::<Vec<_>>();
    // Derive streams in the same factor-major order as a full batch, then zip by path.
    for factor in factors {
      for ((group, _), (sampler, _)) in groups.iter_mut().zip(factor.chunked_samplers(m)) {
        group.push(sampler);
      }
    }
    let f = &f;
    try_collect_chunks(groups, m, |mut samplers| {
      let mut path = Array2::zeros((count * D, n));
      let mut rows = std::array::from_fn(|_| Array1::zeros(n));
      move || {
        for (i, sampler) in samplers.iter_mut().enumerate() {
          sampler.try_sample_into(&mut rows)?;
          for (plane, row) in rows.iter().enumerate() {
            path.row_mut(plane * count + i).assign(row);
          }
        }
        Ok(f(&path))
      }
    })
  }
}

#[cfg(device_backend)]
pub(super) fn device_map<T: FloatExt, const D: usize, P, R: Send>(
  device: &impl EulerKernel<T>,
  factors: &[P],
  n: usize,
  m: usize,
  f: impl Fn(&Array2<T>) -> R + Sync,
) -> Result<Vec<R>, DeviceError>
where
  P: EulerSystem<T, D, Output = [Array1<T>; D]>,
{
  check_path_index(m)?;
  let count = factors.len();
  let height = count
    .checked_mul(D)
    .ok_or_else(|| DeviceError::Launch("too many factor rows".into()))?;
  let elements = n
    .checked_mul(height)
    .ok_or_else(|| DeviceError::Launch("factor path too large".into()))?;
  let mut rows = crate::device::chunk_rows(device.batch_budget(), elements, size_of::<T>());
  let mut seeds = Vec::with_capacity(count);
  for factor in factors {
    seeds.push(factor.device_seed());
    rows = rows.min(system_rows(device, factor).1);
  }

  map_chunks(m, rows, (height, n), f, |first, paths| {
    let len = paths.len();
    for (i, (factor, &seed)) in factors.iter().zip(&seeds).enumerate() {
      device.euler_system_kernel_lend(factor, first, len, seed, |planes| {
        for (plane, batch) in planes.outer_iter().take(D).enumerate() {
          for (path, row) in paths.iter_mut().zip(batch.outer_iter()) {
            path.row_mut(plane * count + i).assign(&row);
          }
        }
      })?;
    }
    Ok(())
  })
}

#[cfg(any(test, device_backend))]
fn map_chunks<T: FloatExt, R>(
  m: usize,
  rows: usize,
  shape: (usize, usize),
  f: impl Fn(&Array2<T>) -> R,
  mut fill: impl FnMut(usize, &mut [Array2<T>]) -> Result<(), DeviceError>,
) -> Result<Vec<R>, DeviceError> {
  let mut out = Vec::with_capacity(m);
  let mut paths = Vec::new();
  crate::device::over_chunks(m, rows, |first, len| {
    paths.resize_with(len, || Array2::zeros(shape));
    // A retry can discard an incomplete chunk. Callbacks run only after all loans return.
    fill(first, &mut paths)?;
    out.extend(paths.iter().map(&f));
    Ok(())
  })?;
  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_failed_factor_retries_before_any_callback_for_that_chunk() {
    let mut starts = Vec::new();
    let result = map_chunks(
      11,
      4,
      (2, 1),
      |path: &Array2<f64>| (path[[0, 0]], path[[1, 0]]),
      |first, paths| {
        starts.push((first, paths.len()));
        for (i, path) in paths.iter_mut().enumerate() {
          path[[0, 0]] = (first + i) as f64;
        }
        if first == 4 && paths.len() > 2 {
          return Err(DeviceError::OutOfMemory("second factor".into()));
        }
        for path in paths {
          path[[1, 0]] = 10.0 + path[[0, 0]];
        }
        Ok(())
      },
    )
    .unwrap();
    assert_eq!(starts, [(0, 4), (4, 4), (4, 2), (6, 2), (8, 2), (10, 1)]);
    assert_eq!(
      result,
      (0..11)
        .map(|i| (f64::from(i), f64::from(i + 10)))
        .collect::<Vec<_>>()
    );
  }

  #[test]
  fn one_path_allocation_failure_propagates_without_running_a_callback() {
    let result: Result<Vec<()>, _> = map_chunks(
      5,
      2,
      (2, 1),
      |_: &Array2<f32>| unreachable!(),
      |_, _| Err(DeviceError::OutOfMemory("one factor".into())),
    );
    assert!(matches!(result, Err(DeviceError::OutOfMemory(_))));
  }
}
