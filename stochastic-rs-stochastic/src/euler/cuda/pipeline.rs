//! Alternate two streams so a completed chunk copies back while the next runs.

use std::any::TypeId;

use super::*;

pub(super) fn pipelined_paths<T: FloatExt>(
  ordinal: usize,
  input: Inputs<T>,
  m: usize,
  rows: usize,
) -> Result<Array3<T>> {
  if TypeId::of::<T>() == TypeId::of::<f64>() {
    pipelined(ordinal, input.precision::<f64>(), m, rows)
  } else {
    pipelined(ordinal, input.precision::<f32>(), m, rows)
  }
}

fn pipelined<T: FloatExt, R: CachedOut>(
  ordinal: usize,
  input: &Inputs<R>,
  m: usize,
  rows: usize,
) -> Result<Array3<T>> {
  let Launcher {
    cache,
    streams,
    func,
  } = input.launcher(ordinal)?;
  let planes = input.planes();
  let n = input.n;
  let mut host = Array3::<T>::zeros((planes, m, n));
  // Both staging buffers come from the cache: pinning pages is a syscall that scales with the
  // allocation, a gigabyte each at the default budget.
  let mut staging = {
    let kernels = &mut *cache.lock();
    [
      take_staging::<R>(kernels, 0, planes * rows * n)?,
      take_staging::<R>(kernels, 1, planes * rows * n)?,
    ]
  };
  // Per slot: the device buffer kept alive until its copy has landed, and
  // the `(first, len)` rows the staging buffer holds.
  let mut in_flight: [Option<(usize, usize)>; 2] = [None, None];
  let drain = |staging: &mut [PinnedHost<R>; 2],
               slot: usize,
               in_flight: &mut [Option<(usize, usize)>; 2],
               host: &mut Array3<T>|
   -> Result<()> {
    if let Some((f0, l0)) = in_flight[slot].take() {
      let src = super::launch::host_slice::<T, _>(staging[slot].wait()?);
      let host = host.as_slice_mut().expect("row-major batch");
      // A chunk holds its own planes back to back; the batch holds each
      // plane whole, so the rows land one plane at a time.
      for c in 0..planes {
        let to = (c * m + f0) * n;
        host[to..to + l0 * n].copy_from_slice(&src[c * l0 * n..(c + 1) * l0 * n]);
      }
    }
    Ok(())
  };
  // The two output buffers the pipeline alternates between, sized for the largest chunk and
  // kept across calls: allocating them per chunk cost more than the kernel.
  let mut buffers = {
    let kernels = &mut *cache.lock();
    let need = planes * rows * n;
    [
      take_output::<R>(kernels, &streams[0], 0, need)?,
      take_output::<R>(kernels, &streams[1], 1, need)?,
    ]
  };
  // cudarc orders the second stream's reads after the uploads on the first. Both
  // staging buffers drain before these immutable inputs are released.
  let tables = input.upload(&streams[0])?;
  let mut first = 0;
  let mut k = 0;
  while first < m {
    let len = rows.min(m - first);
    let slot = k % 2;
    drain(&mut staging, slot, &mut in_flight, &mut host)?;
    let dimensions = launch_scalars(n, first, len, 0)?;
    input.launch(
      &streams[slot],
      &func,
      &tables,
      dimensions,
      None,
      &mut buffers[slot],
    )?;
    staging[slot].enqueue(&buffers[slot], planes * len * n)?;
    in_flight[slot] = Some((first, len));
    first += len;
    k += 1;
  }
  drain(&mut staging, 0, &mut in_flight, &mut host)?;
  drain(&mut staging, 1, &mut in_flight, &mut host)?;
  {
    let kernels = &mut *cache.lock();
    let [b0, b1] = buffers;
    return_output(kernels, 0, b0);
    return_output(kernels, 1, b1);
    let [s0, s1] = staging;
    return_staging(kernels, 0, s0);
    return_staging(kernels, 1, s1);
  }
  Ok(host)
}
