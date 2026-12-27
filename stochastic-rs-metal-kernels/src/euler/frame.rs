//! Euler recursion shared by concrete family and jump/gamma entrypoints.

use metal_oxide_device::{ReadBuffer, WriteBuffer, uninit_array};

use super::args::EulerArgs;
use super::draws;
use super::families::{Family, Inputs};
use super::jumps;
use super::{memory, program};

fn initial_inputs(dt: f32) -> Inputs {
  Inputs {
    dt,
    curve: [0.0; 8],
    count: 0.0,
    jump: 0.0,
    gamma: [0.0; 2],
    uniform: [0.0; 4],
    lift: 0.0,
    convolution: 0.0,
    series: 0.0,
    arrival: 0.0,
    exponential: 0.0,
    series_uniform: [0.0; 2],
    inverse: 0.0,
    spacing: 0.0,
    program: [0.0; 2],
    noise: [0.0; 4],
  }
}

/// # Safety
/// An active curve (`slot < count`) has `steps` values and `step` is in its grid.
unsafe fn curve_value(
  buffer: ReadBuffer<f32>,
  count: u32,
  steps: u32,
  step: u32,
  slot: u32,
) -> f32 {
  if slot < count {
    // SAFETY: the caller guarantees the active curve covers this step.
    unsafe { buffer.load_unchecked(slot * steps + step) }
  } else {
    0.0
  }
}

/// Constant slots keep the curves out of private memory.
///
/// # Safety
/// Curves contain `n_curves * steps` values with at most eight curves.
unsafe fn curves(buffer: ReadBuffer<f32>, count: u32, steps: u32, step: u32) -> [f32; 8] {
  // SAFETY: forwarded from the caller for every slot.
  unsafe {
    [
      curve_value(buffer, count, steps, step, 0),
      curve_value(buffer, count, steps, step, 1),
      curve_value(buffer, count, steps, step, 2),
      curve_value(buffer, count, steps, step, 3),
      curve_value(buffer, count, steps, step, 4),
      curve_value(buffer, count, steps, step, 5),
      curve_value(buffer, count, steps, step, 6),
      curve_value(buffer, count, steps, step, 7),
    ]
  }
}

/// Constant components keep the reported values out of private memory.
///
/// # Safety
/// Output covers `components * paths * steps` values. The family has at most
/// four reported components, and path and step select a valid output cell.
unsafe fn write(
  output: WriteBuffer<f32>,
  args: EulerArgs,
  path: u32,
  step: u32,
  components: u32,
  values: [f32; 4],
) {
  let plane = args.paths * args.steps;
  let cell = path * args.steps + step;
  // SAFETY: every thread owns all components and grid points of its path.
  unsafe {
    if components > 0 {
      output.store_unchecked(cell, values[0]);
    }
    if components > 1 {
      output.store_unchecked(plane + cell, values[1]);
    }
    if components > 2 {
      output.store_unchecked(2 * plane + cell, values[2]);
    }
    if components > 3 {
      output.store_unchecked(3 * plane + cell, values[3]);
    }
  }
}

/// # Safety
/// The fractional streams cover this path and step, with at most two supplied components.
unsafe fn fractional_noise(
  args: EulerArgs,
  increments: ReadBuffer<f32>,
  path: u32,
  step: u32,
  mut noise: [f32; 4],
) -> [f32; 4] {
  let first = if args.step_first == 0 { 1 } else { 0 };
  let length = args.steps - first;
  let offset = path * args.increments * length + (step - first);
  // SAFETY: the first plane is present, and the second is read only for paired streams.
  unsafe {
    noise[0] = increments.load_unchecked(offset);
    if args.increments > 1 {
      noise[1] = increments.load_unchecked(offset + length);
    }
  }
  noise
}

fn step_events<F: Family, const JUMPS: bool, const GAMMA: bool>(
  args: EulerArgs,
  global: u32,
  step_word: u32,
  mut input: Inputs,
) -> Inputs {
  let key = [args.seed_lo, args.seed_hi];
  if JUMPS && args.has_jumps != 0 && (F::READS_COUNT || F::READS_JUMP || F::READS_GAMMA) {
    input.count = draws::poisson(global, step_word, key, args.jump_lambda, args.dt);
  }
  if GAMMA && F::READS_GAMMA {
    if args.gamma_law > 0 {
      let shape = args.g1_shape + args.g1_per * input.count;
      input.gamma[0] = draws::gamma(global, step_word, key, 0, shape, args.g1_scale);
    }
    if args.gamma_law > 1 {
      let shape = args.g2_shape + args.g2_per * input.count;
      input.gamma[1] = draws::gamma(global, step_word, key, 1, shape, args.g2_scale);
    }
  }
  if JUMPS && F::READS_JUMP {
    input.jump = jumps::draw(
      global,
      step_word,
      key,
      args.jump_law,
      args.jump_a,
      args.jump_b,
      args.jump_c,
      input.count,
    );
  }
  input
}

/// # Safety
/// The shape matches the family and jump/gamma flags. Output, parameter,
/// increment and curve buffers cover the launch; their sizes fit u32.
/// `steps` is nonzero, gamma_law is at most two, and increments is at most two;
/// `FRACTIONAL` holds exactly when increments is nonzero.
/// Scratch capacities match the family. Active lift, history, series and
/// table dimensions fit them; programs satisfy the fixed-stack encoding.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run<
  F: Family,
  const JUMPS: bool,
  const GAMMA: bool,
  const LIFT: usize,
  const BLOCK: usize,
  const FRACTIONAL: bool,
>(
  output: WriteBuffer<f32>,
  params: ReadBuffer<f32>,
  args: EulerArgs,
  increments: ReadBuffer<f32>,
  curve: ReadBuffer<f32>,
  lift_decay: ReadBuffer<f32>,
  lift_weight: ReadBuffer<f32>,
  lift_drift_scale: ReadBuffer<f32>,
  program: ReadBuffer<f32>,
) {
  let path = crate::index();
  if path >= args.paths || args.steps == 0 {
    return;
  }
  let global = args.first_path.wrapping_add(path);
  let key = [args.seed_lo, args.seed_hi];
  let mut state = args.x0;
  let mut input = initial_inputs(args.dt);
  // SAFETY: only the active lift nodes are read, and they are zeroed first.
  let mut drift_history: [f32; LIFT] = unsafe { uninit_array() };
  let mut shock_history: [f32; LIFT] = unsafe { uninit_array() };
  let lift_nodes = memory::init_lift::<F, LIFT>(args, &mut drift_history, &mut shock_history);
  // SAFETY: series, table and history clauses write each cell before reading it.
  let mut block: [f32; BLOCK] = unsafe { uninit_array() };
  // SAFETY: the live series writes one cell per term before the step loop reads it.
  let mut live_cell: [u32; BLOCK] = unsafe { uninit_array() };
  let mut table_position = 1u32;
  // SAFETY: launch validation establishes every buffer's extent.
  unsafe {
    input.curve = curves(curve, args.n_curves, args.steps, 0);
    if F::HAS_SERIES && args.series_n != 0 {
      memory::prepare_series::<F, BLOCK>(args, params, global, input, &mut block, &mut live_cell);
    }
    if F::HAS_TABLE && args.table_n >= 2 && args.table_n <= BLOCK as u32 {
      input.spacing = memory::build_table::<F, BLOCK>(args, params, global, input, &mut block);
    }
    let reported = F::report(params, state, input);
    if args.step_first == 0 {
      write(output, args, path, 0, F::COMPONENTS, reported);
    }
    for step in (if args.step_first == 0 { 1 } else { 0 })..args.steps {
      let step_word = draws::opaque_step(step, global);
      // Fractional increments replace the first `increments` components, which are not drawn.
      if F::NOISES > 0 && !FRACTIONAL {
        input.noise[0] = args.sqrt_dt * draws::noise(global, step_word, 0, key);
      }
      if F::NOISES > 1 && (!FRACTIONAL || args.increments < 2) {
        input.noise[1] = args.sqrt_dt * draws::noise(global, step_word, 1, key);
      }
      if F::NOISES > 2 {
        input.noise[2] = args.sqrt_dt * draws::noise(global, step_word, 2, key);
      }
      if F::NOISES > 3 {
        input.noise[3] = args.sqrt_dt * draws::noise(global, step_word, 3, key);
      }
      if FRACTIONAL {
        input.noise = fractional_noise(args, increments, path, step, input.noise);
      }
      input.curve = curves(curve, args.n_curves, args.steps, step);
      if F::HAS_UNIFORMS {
        input.uniform = draws::uniforms(global, step_word, key);
      }
      if F::HAS_SERIES && args.series_n != 0 {
        input.series = memory::series_at::<F, BLOCK>(
          args, params, global, step, state, input, &block, &live_cell,
        );
      }
      if F::HAS_TABLE && args.table_n >= 2 && args.table_n <= BLOCK as u32 {
        input.inverse = memory::inverse_at(&block, args, &mut table_position, step, input.spacing);
      }
      if JUMPS || GAMMA {
        input = step_events::<F, JUMPS, GAMMA>(args, global, step_word, input);
      }
      if F::HAS_PROGRAM {
        input.program = program::evaluate(program, args.program_n, input.curve[0], state[0]);
      }
      let mut lift = [0.0; 4];
      if F::HAS_LIFT && args.has_lift != 0 {
        lift = F::lift(params, state, input);
        let mut history = 0.0;
        for node in 0u32..lift_nodes {
          history += lift_weight.load_unchecked(node)
            * (drift_history[node as usize] + shock_history[node as usize]);
        }
        input.lift =
          args.lift_x0 + args.lift_db * lift[0] + history + args.lift_fb * lift[1] * lift[2];
      }
      if F::HAS_HISTORY && args.hist_slot != u32::MAX {
        let previous = if args.step_first != 0 { step } else { step - 1 };
        let pushed = F::history(params, state, input)[0];
        if previous < BLOCK as u32 {
          block[previous as usize] = pushed;
          input.convolution =
            memory::convolution(&block, curve, args.hist_slot * args.steps, previous);
        }
      }
      state = F::step(params, state, input);
      if F::HAS_LIFT && args.has_lift != 0 {
        for node in 0u32..lift_nodes {
          drift_history[node as usize] = lift_decay.load_unchecked(node)
            * drift_history[node as usize]
            + lift_drift_scale.load_unchecked(node) * lift[0];
          shock_history[node as usize] =
            lift_decay.load_unchecked(node) * (shock_history[node as usize] + lift[1] * lift[2]);
        }
      }
      let reported = F::report(params, state, input);
      write(output, args, path, step, F::COMPONENTS, reported);
    }
  }
}
