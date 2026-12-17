//! Terminal values in SIMD groups, followed by exactly the remaining scalar paths.

use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::normal::SimdNormal;

use super::chunks::MAX_CHUNKS;
use super::*;
use crate::mc::McEstimate;
use crate::mc::Welford;

// SimdFloatExt exchanges one vector through a fixed-size array.
const LANES: usize = 8;
const BATCH_MIN: usize = MAX_CHUNKS * LANES - MAX_CHUNKS / 2;

pub(crate) struct TerminalBatch {
  pub(crate) groups: usize,
  pub(crate) tail: usize,
}

impl TerminalBatch {
  pub(crate) fn new(len: usize) -> Self {
    Self {
      groups: len / LANES,
      tail: len % LANES,
    }
  }

  pub(crate) fn draws<T: FloatExt>(&self, steps: usize) -> Array1<T> {
    Array1::zeros(steps * LANES)
  }
}

/// A chunk owns its random stream. The consumer may write the terminals or reduce them in place.
pub(crate) trait TerminalSampler<T: FloatExt>: PathSampler<T> {
  fn visit_terminals(&mut self, len: usize, emit: impl FnMut(T));
}

/// Batch once at least half the chunks can run a full SIMD group.
pub(crate) fn batched_terminals<'a, T: FloatExt, P: ProcessExt<T>>(
  process: &'a P,
  m: usize,
  last: impl Fn(&P::Output) -> T + Sync,
) -> Array1<T>
where
  P::Sampler<'a>: TerminalSampler<T>,
{
  if m < BATCH_MIN {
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

/// One normal fill per path keeps the stream identical on uneven grids. Return the scalar tail.
#[must_use]
pub(crate) fn normal_terminals<T: FloatExt>(
  normal: &mut Seeded<SimdNormal<T>>,
  steps: usize,
  len: usize,
  initial: T,
  step: impl Fn(T::Simd, T::Simd) -> T::Simd,
  mut emit: impl FnMut(T),
) -> usize {
  let batch = TerminalBatch::new(len);
  if batch.groups == 0 {
    return batch.tail;
  }
  let mut buf = batch.draws(steps);
  let draws = buf.as_slice_mut().unwrap();
  for _ in 0..batch.groups {
    for lane in draws.chunks_exact_mut(steps) {
      normal.fill_slice(lane);
    }
    let mut x = T::splat(initial);
    for z in gather_steps::<T>(draws, steps) {
      x = step(x, z);
    }
    T::simd_to_array(x).into_iter().for_each(&mut emit);
  }
  batch.tail
}

#[inline]
pub(crate) fn gather_steps<T: FloatExt>(
  draws: &[T],
  steps: usize,
) -> impl Iterator<Item = T::Simd> {
  let mut lanes = draws.chunks_exact(steps);
  let rows: [&[T]; LANES] = std::array::from_fn(|_| lanes.next().unwrap());
  (0..steps).map(move |i| T::simd_from_array(std::array::from_fn(|lane| rows[lane][i])))
}
