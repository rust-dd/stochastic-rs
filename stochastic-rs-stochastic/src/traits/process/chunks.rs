use std::convert::Infallible;

use super::*;
use crate::buffer::try_collect_chunks;

/// Upper bound on the chunks of `sample_par` / `sample_map`: each costs one sequential `sampler()`
/// call, which is not cheap for `Cir2F` with a Python `Fn1D`; 64 still saturates any rayon pool.
pub(super) const MAX_CHUNKS: usize = 64;

/// Number of chunks for `m` paths, a function of `m` alone: reading `rayon::current_num_threads()`
/// would make one seed give different output under different pools. `Accelerate`'s fGN reuses it.
pub(crate) fn chunk_count(m: usize) -> usize {
  m.min(MAX_CHUNKS)
}

/// Splits `m` into `chunks` contiguous lengths in chunk order, the first `m % chunks` one longer.
/// Total: `chunks == 0`, which only `chunk_count(0)` gives, yields nothing and divides nothing.
pub(crate) fn chunk_lens(m: usize, chunks: usize) -> impl Iterator<Item = usize> {
  let base = m.checked_div(chunks).unwrap_or(0);
  let rem = m.checked_rem(chunks).unwrap_or(0);
  (0..chunks).map(move |i| base + usize::from(i < rem))
}

/// The trait's default `sample_map`: chunked host samplers on rayon, chunk order
/// preserved. A backend-parameterised process calls this on its host path.
pub(crate) fn try_sample_map_chunked<T: FloatExt, P: ProcessExt<T> + ?Sized, R: Send>(
  p: &P,
  m: usize,
  f: impl Fn(&P::Output) -> R + Sync,
) -> Result<Vec<R>, DeviceError> {
  if m == 0 {
    return Ok(Vec::new());
  }
  if m == 1 {
    return Ok(vec![f(&p.try_sample()?)]);
  }
  let f = &f;
  try_collect_chunks(p.chunked_samplers(m), m, |mut sampler| {
    let mut slot = None;
    move || {
      let path = if let Some(buf) = &mut slot {
        sampler.try_sample_into(buf)?;
        buf
      } else {
        slot.insert(sampler.try_sample()?)
      };
      Ok(f(path))
    }
  })
}

/// The trait's default `sample_par`: chunked host samplers on rayon, chunk order
/// preserved. A backend-parameterised process calls this on its host path.
pub(crate) fn sample_par_chunked<T: FloatExt, P: ProcessExt<T> + ?Sized>(
  p: &P,
  m: usize,
) -> Vec<P::Output> {
  if m == 0 {
    return Vec::new();
  }
  if m == 1 {
    return vec![p.sample()];
  }
  let chunks = p.chunked_samplers(m);
  if chunks.len() == m {
    return chunks
      .into_par_iter()
      .map(|(mut sampler, _)| sampler.sample())
      .collect();
  }
  try_collect_chunks(chunks, m, |mut sampler| {
    move || Ok::<_, Infallible>(sampler.sample())
  })
  .unwrap()
}

/// [`sample_par_chunked`] through `try_sample`: the same chunks and samplers in the same order, so
/// a host process yields bit-identical paths and a device process reports its failure.
pub(crate) fn try_sample_par_chunked<T: FloatExt, P: ProcessExt<T> + ?Sized>(
  p: &P,
  m: usize,
) -> Result<Vec<P::Output>, DeviceError> {
  if m == 0 {
    return Ok(Vec::new());
  }
  if m == 1 {
    return Ok(vec![p.try_sample()?]);
  }
  try_collect_chunks(p.chunked_samplers(m), m, |mut sampler| {
    move || sampler.try_sample()
  })
}

#[cfg(test)]
mod tests {
  use rayon::ThreadPoolBuilder;
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;
  use crate::diffusion::gbm::Gbm;

  #[test]
  fn uneven_chunks_preserve_order_and_the_next_draw() {
    let run = |threads| {
      ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| {
          let model = || Gbm::new(0.05_f64, 0.2, 17, 100.0, None, Deterministic::new(17));
          let (mapped, sampled, fallible) = (model(), model(), model());
          let mut results = Vec::new();
          for n in [0, 1, 32, 63, 64, 65, 127, 513] {
            let paths = sample_par_chunked(&sampled, n);
            let owned = try_sample_map_chunked(&mapped, n, Clone::clone).unwrap();
            assert_eq!(owned, paths);
            assert_eq!(try_sample_par_chunked(&fallible, n).unwrap(), paths);
            let next = sampled.sample();
            assert_eq!(mapped.sample(), next);
            assert_eq!(fallible.sample(), next);
            results.push((paths, next));
          }
          results
        })
    };
    assert_eq!(run(1), run(4));
  }

  #[derive(Clone, Copy)]
  struct FailingSampler {
    fail_first: bool,
  }

  impl crate::traits::Sealed for FailingSampler {}

  impl PathSampler<f64> for FailingSampler {
    type Output = Array1<f64>;

    fn sample_into(&mut self, _: &mut Self::Output) {
      panic!("unexpected infallible refill");
    }

    fn sample(&mut self) -> Self::Output {
      panic!("unexpected infallible draw");
    }

    fn try_sample(&mut self) -> Result<Self::Output, DeviceError> {
      if self.fail_first {
        Err(DeviceError::Launch("first draw".into()))
      } else {
        Ok(Array1::zeros(1))
      }
    }

    fn try_sample_into(&mut self, _: &mut Self::Output) -> Result<(), DeviceError> {
      Err(DeviceError::Launch("refill".into()))
    }
  }

  impl ProcessExt<f64> for FailingSampler {
    type Output = Array1<f64>;
    type Sampler<'a> = Self;
    fn sampler(&self) -> Self {
      *self
    }
  }

  #[test]
  fn fallible_maps_return_errors_on_initial_draw_and_reused_buffers() {
    for (m, fail_first, message) in [
      (1, true, "first draw"),
      (64, true, "first draw"),
      (65, false, "refill"),
    ] {
      let process = FailingSampler { fail_first };
      let failure = DeviceError::Launch(message.into());
      assert_eq!(process.try_sample_map(m, |x| x[0]).unwrap_err(), failure);
      assert_eq!(
        process.try_sample_map_view(m, |x| x[0]).unwrap_err(),
        failure
      );
    }
  }
}
