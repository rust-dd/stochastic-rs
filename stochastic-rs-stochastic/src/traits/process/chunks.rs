use std::convert::Infallible;

use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::normal::SimdNormal;

use super::*;
use crate::buffer::try_collect_chunks;
use crate::mc::McEstimate;
use crate::mc::Welford;

/// Upper bound on the chunks of `sample_par` / `sample_map`: each costs one sequential `sampler()`
/// call, which is not cheap for `Cir2F` with a Python `Fn1D`; 64 still saturates any rayon pool.
const MAX_CHUNKS: usize = 64;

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
pub(crate) fn sample_map_chunked<T: FloatExt, P: ProcessExt<T> + ?Sized, R: Send>(
  p: &P,
  m: usize,
  f: impl Fn(&P::Output) -> R + Sync,
) -> Vec<R> {
  if m == 0 {
    return Vec::new();
  }
  if m == 1 {
    return vec![f(&p.sample())];
  }
  let chunks = p.chunked_samplers(m);
  if chunks.len() == m {
    return chunks
      .into_par_iter()
      .map(|(mut sampler, _)| f(&sampler.sample()))
      .collect();
  }
  let f = &f;
  try_collect_chunks(chunks, m, |mut sampler| {
    let mut slot = None;
    move || {
      let path = if let Some(buf) = &mut slot {
        sampler.sample_into(buf);
        buf
      } else {
        slot.insert(sampler.sample())
      };
      Ok::<_, Infallible>(f(path))
    }
  })
  .unwrap()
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

/// A chunk owns its random stream. The consumer may write the terminals or reduce them in place.
pub(crate) trait TerminalSampler<T: FloatExt>: PathSampler<T> {
  fn visit_terminals(&mut self, len: usize, emit: impl FnMut(T));
}

/// At 7½ paths per chunk, at least half the chunks can run a full group of eight.
pub(crate) fn batched_terminals<'a, T: FloatExt, P: ProcessExt<T>>(
  process: &'a P,
  m: usize,
  last: impl Fn(&P::Output) -> T + Sync,
) -> Array1<T>
where
  P::Sampler<'a>: TerminalSampler<T>,
{
  if m < MAX_CHUNKS * 7 + MAX_CHUNKS / 2 {
    return Array1::from_vec(process.sample_map(m, last));
  }
  terminal_chunks(process, m)
}

pub(crate) fn terminal_chunks<'a, T: FloatExt, P: ProcessExt<T>>(
  process: &'a P,
  m: usize,
) -> Array1<T>
where
  P::Sampler<'a>: TerminalSampler<T>,
{
  let mut out = Array1::zeros(m);
  let mut rest = out.as_slice_mut().unwrap();
  let mut work = Vec::with_capacity(chunk_count(m));
  for (sampler, len) in process.chunked_samplers(m) {
    let (here, tail) = rest.split_at_mut(len);
    work.push((sampler, here));
    rest = tail;
  }
  work.into_par_iter().for_each(|(mut sampler, dst)| {
    let len = dst.len();
    let mut slots = dst.iter_mut();
    sampler.visit_terminals(len, |value| *slots.next().unwrap() = value);
  });
  out
}

pub(crate) fn terminal_estimate<'a, T: FloatExt, P: ProcessExt<T>>(
  process: &'a P,
  m: usize,
  payoff: impl Fn(T) -> T + Sync,
) -> McEstimate<T>
where
  P::Sampler<'a>: TerminalSampler<T>,
{
  let parts = process
    .chunked_samplers(m)
    .into_par_iter()
    .map(|(mut sampler, len)| {
      let mut acc = Welford::default();
      sampler.visit_terminals(len, |x| acc.push(payoff(x)));
      acc
    })
    .collect::<Vec<_>>();
  let mut total = Welford::default();
  for part in &parts {
    total.merge(part);
  }
  (&total).into()
}

/// A partial group must consume exactly its own paths, even when it is a chunk's only group.
pub(crate) fn terminal_tail<T: FloatExt, P: PathSampler<T>>(
  sampler: &mut P,
  len: usize,
  mut emit: impl FnMut(T),
  last: impl Fn(&P::Output) -> T,
) {
  if len == 0 {
    return;
  }
  let mut path = sampler.sample();
  emit(last(&path));
  for _ in 1..len {
    sampler.sample_into(&mut path);
    emit(last(&path));
  }
}

/// One normal fill per path keeps the stream identical even at a non-vector-sized time grid.
pub(crate) fn normal_terminals<T: FloatExt>(
  normal: &mut Seeded<SimdNormal<T>>,
  steps: usize,
  groups: usize,
  initial: T,
  step: impl Fn(T::Simd, T::Simd) -> T::Simd,
  mut emit: impl FnMut(T),
) {
  if groups == 0 {
    return;
  }
  let mut buf = Array1::zeros(steps * 8);
  let draws = buf.as_slice_mut().unwrap();
  for _ in 0..groups {
    for lane in draws.chunks_exact_mut(steps) {
      normal.fill_slice(lane);
    }
    let mut x = T::splat(initial);
    for z in gather_steps::<T>(draws, steps) {
      x = step(x, z);
    }
    T::simd_to_array(x).into_iter().for_each(&mut emit);
  }
}

#[inline]
pub(crate) fn gather_steps<T: FloatExt>(
  draws: &[T],
  steps: usize,
) -> impl Iterator<Item = T::Simd> {
  let mut lanes = draws.chunks_exact(steps);
  let rows: [&[T]; 8] = std::array::from_fn(|_| lanes.next().unwrap());
  (0..steps).map(move |i| T::simd_from_array(std::array::from_fn(|lane| rows[lane][i])))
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
            let owned = sample_map_chunked(&mapped, n, Clone::clone);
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
}
