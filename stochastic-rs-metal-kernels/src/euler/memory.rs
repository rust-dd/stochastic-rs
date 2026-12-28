//! Per-path series arrivals, inverse-clock tables and history convolution.

use metal_oxide_device::ReadBuffer;

use super::args::EulerArgs;
use super::draws::{exponential, words};
use super::families::{Family, Inputs};
use super::philox::{SITE_SERIES, SITE_SERIES_MARKS, SITE_SERIES_TIME, SITE_TABLE, u01_f32};

/// The term's arrival gap (the first two words) and its exponential (the last two).
fn arrival(path: u32, term: u32, key: [u32; 2]) -> [u32; 4] {
  words(path, 0, SITE_SERIES, term, key)
}

fn gap(arrival: [u32; 4]) -> f32 {
  exponential(arrival[0], arrival[1])
}

/// # Safety
/// `steps` is nonzero, so the scaled unit uniform lies in `(0, steps - 1)`.
unsafe fn cell(path: u32, term: u32, key: [u32; 2], steps: u32) -> u32 {
  let uniform = u01_f32(words(path, 0, SITE_SERIES_TIME, term, key)[0]);
  let ratio = uniform * (steps - 1) as f32;
  // SAFETY: the ratio is finite, nonnegative and at most steps - 1.
  let mut cell = unsafe { ratio.to_int_unchecked::<u32>() };
  if (cell as f32) < ratio {
    cell += 1;
  }
  if cell < 1 {
    cell = 1;
  }
  if cell > steps - 1 {
    cell = steps - 1;
  }
  cell
}

fn term(
  mut input: Inputs,
  path: u32,
  term: u32,
  key: [u32; 2],
  arrival: [u32; 4],
  clock: f32,
) -> Inputs {
  input.arrival = clock;
  input.exponential = exponential(arrival[2], arrival[3]);
  let marks = words(path, 0, SITE_SERIES_MARKS, term, key);
  input.series_uniform = [u01_f32(marks[0]), u01_f32(marks[2])];
  input
}

/// Table extent of the first attempt; later attempts double it.
fn table_extent(args: EulerArgs, horizon: f32) -> f32 {
  if args.table_u0 <= 0.0 {
    if horizon > 1.0 { horizon } else { 1.0 }
  } else {
    args.table_u0
  }
}

/// Uniforms of one table node in one attempt.
fn table_uniforms(path: u32, attempt: u32, node: u32, key: [u32; 2]) -> [f32; 2] {
  let pair = words(path, attempt, SITE_TABLE, node, key);
  [u01_f32(pair[0]), u01_f32(pair[2])]
}

pub(super) fn init_lift<F: Family, const LIFT: usize>(
  args: EulerArgs,
  drift_history: &mut [f32; LIFT],
  shock_history: &mut [f32; LIFT],
) -> u32 {
  let lift_nodes = if args.lift_n < LIFT as u32 {
    args.lift_n
  } else {
    LIFT as u32
  };
  if F::HAS_LIFT && args.has_lift != 0 {
    for node in 0u32..lift_nodes {
      drift_history[node as usize] = 0.0;
      shock_history[node as usize] = 0.0;
    }
  }
  lift_nodes
}

/// # Safety
/// The parameter buffer matches the family. The step count is nonzero.
pub(super) unsafe fn prepare_series<F: Family, const BLOCK: usize>(
  args: EulerArgs,
  params: ReadBuffer<f32>,
  global: u32,
  input: Inputs,
  block: &mut [f32; BLOCK],
  live_cell: &mut [u32; BLOCK],
) {
  let key = [args.seed_lo, args.seed_hi];
  if args.series_live == 0 {
    let cells = if args.steps < BLOCK as u32 {
      args.steps
    } else {
      BLOCK as u32
    };
    for cell in 0u32..cells {
      block[cell as usize] = 0.0;
    }
  }
  let mut clock = 0.0;
  let mut j = 1u32;
  while j <= args.series_n {
    let words = arrival(global, j, key);
    clock += gap(words);
    if args.series_live != 0 {
      if j >= 1 && j <= BLOCK as u32 {
        block[(j - 1) as usize] = clock;
        live_cell[(j - 1) as usize] = unsafe { cell(global, j, key, args.steps) };
      }
    } else {
      let term = term(input, global, j, key, words, clock);
      let cell = unsafe { cell(global, j, key, args.steps) };
      if cell < BLOCK as u32 {
        block[cell as usize] += unsafe { F::series(params, args.x0, term)[0] };
      }
    }
    j += 1;
  }
}

/// # Safety
/// The matching series was prepared for this path and its parameters cover the family.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn series_at<F: Family, const BLOCK: usize>(
  args: EulerArgs,
  params: ReadBuffer<f32>,
  global: u32,
  step: u32,
  state: [f32; 4],
  mut input: Inputs,
  block: &[f32; BLOCK],
  live_cell: &[u32; BLOCK],
) -> f32 {
  if args.series_live == 0 {
    return if step < BLOCK as u32 {
      block[step as usize]
    } else {
      0.0
    };
  }
  let key = [args.seed_lo, args.seed_hi];
  input.series = 0.0;
  let terms = if args.series_n < BLOCK as u32 {
    args.series_n
  } else {
    BLOCK as u32
  };
  let mut j = 1u32;
  while j <= terms {
    if live_cell[(j - 1) as usize] == step {
      let words = arrival(global, j, key);
      input = term(input, global, j, key, words, block[(j - 1) as usize]);
      input.series += unsafe { F::series(params, state, input)[0] };
    }
    j += 1;
  }
  input.series
}

/// # Safety
/// The parameter buffer matches the family and the table has 2..=BLOCK nodes.
pub(super) unsafe fn build_table<F: Family, const BLOCK: usize>(
  args: EulerArgs,
  params: ReadBuffer<f32>,
  global: u32,
  mut input: Inputs,
  block: &mut [f32; BLOCK],
) -> f32 {
  let key = [args.seed_lo, args.seed_hi];
  let horizon = args.dt * (args.steps - 1) as f32;
  let mut maximum = table_extent(args, horizon);
  for attempt in 0u32..10 {
    input.spacing = maximum / (args.table_n - 1) as f32;
    block[0] = 0.0;
    for node in 1u32..args.table_n {
      let mut draw = input;
      draw.series_uniform = table_uniforms(global, attempt, node, key);
      block[node as usize] =
        block[(node - 1) as usize] + unsafe { F::table(params, args.x0, draw)[0] };
    }
    if block[(args.table_n - 1) as usize] >= horizon {
      break;
    }
    if attempt < 9 {
      maximum *= 2.0;
    }
  }
  input.spacing
}

/// The cursor advances monotonically. Duplicate nodes use the right endpoint.
pub(super) fn inverse_at<const BLOCK: usize>(
  block: &[f32; BLOCK],
  args: EulerArgs,
  position: &mut u32,
  step: u32,
  spacing: f32,
) -> f32 {
  let nodes = args.table_n;
  let time = args.dt * step as f32;
  let mut index = *position;
  while index < nodes && block[index as usize] < time {
    index += 1;
  }
  *position = index;
  if index >= nodes {
    return spacing * (nodes - 1) as f32;
  }
  let previous = block[(index - 1) as usize];
  let current = block[index as usize];
  if current <= previous {
    spacing * index as f32
  } else {
    spacing * (index - 1) as f32 + (time - previous) / (current - previous) * spacing
  }
}

/// # Safety
/// The weight curve and the initialized history both include index `previous`.
pub(super) unsafe fn convolution<const BLOCK: usize>(
  block: &[f32; BLOCK],
  curve: ReadBuffer<f32>,
  weights: u32,
  previous: u32,
) -> f32 {
  let mut convolution = 0.0;
  let mut position = previous;
  loop {
    let weight = unsafe { curve.load_unchecked(weights + (previous - position)) };
    convolution += weight * block[position as usize];
    if position == 0 {
      break;
    }
    position -= 1;
  }
  convolution
}
