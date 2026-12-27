//! One typed argument list for both single launches and the two-stream pipeline.

use std::any::Any;
use std::any::TypeId;

use super::*;
use crate::euler;
use crate::noise::fgn::cuda::sampler::Precision;
use crate::noise::fgn::cuda::sampler::sample_device;

/// All process inputs that stay fixed across the chunks of a batch.
pub(super) struct Inputs<T> {
  params: [T; euler::PARAM_SLOTS],
  x0: [T; 4],
  dt: T,
  family: u32,
  components: u32,
  noises: u32,
  key: [u32; 2],
  pub(super) n: usize,
  curve: Vec<T>,
  use_curve: u32,
  jump_lambda: T,
  use_jumps: u32,
  jump_law: u32,
  jump_a: T,
  jump_b: T,
  jump_c: T,
  step_first: u32,
  gamma_law: u32,
  g1_shape: T,
  g1_scale: T,
  g1_per: T,
  g2_shape: T,
  g2_scale: T,
  g2_per: T,
  lift: [Vec<T>; 3],
  has_lift: u32,
  lift_n: u32,
  lift_db: T,
  lift_fb: T,
  lift_x0: T,
  hist_slot: u32,
  series_n: u32,
  series_live: u32,
  table_n: u32,
  table_u0: T,
  program: Vec<T>,
  program_n: u32,
}

// EulerCoefficients and EulerSystem expose the same launch inputs with different output types.
macro_rules! inputs {
  ($process:ident, $spec:expr, $seed:ident) => {
    Inputs::encode(
      $spec,
      $process.initial_state(),
      $process.grid_points(),
      $process.time_step(),
      $seed,
      $process.curves(),
      $process.jump_intensity(),
      $process.jump_sizes(),
      $process.step_first(),
      $process.gamma_draws(),
      $process.lift_spec(),
      $process.series_terms(),
      $process.table_spec(),
      $process.program_spec(),
    )
  };
}

impl<T: FloatExt> Inputs<T> {
  pub(super) fn from_process(p: &impl EulerCoefficients<T>, seed: u64) -> Self {
    inputs!(p, p.euler_spec(), seed)
  }

  pub(super) fn from_system<const D: usize>(p: &impl euler::EulerSystem<T, D>, seed: u64) -> Self {
    let spec = p.euler_spec();
    euler::check_arity(&spec, D);
    inputs!(p, spec, seed)
  }

  fn encode(
    spec: EulerSpec<T>,
    x0: [T; 4],
    n: usize,
    dt: T,
    seed: u64,
    curves: Option<Vec<Vec<T>>>,
    jump_lambda: Option<T>,
    sizes: Option<euler::JumpSizes<T>>,
    step_first: bool,
    gammas: Option<euler::GammaDraws<T>>,
    lift: Option<euler::LiftSpec<'_, T>>,
    series: Option<u32>,
    table: Option<euler::TableSpec<T>>,
    program: Option<euler::ProgramSpec<'_>>,
  ) -> Self {
    let (family, params) = spec.encode();
    let arity = families::Family::from_code(family).expect("a declared family");
    let (curve, use_curve) = euler::flatten_curves(curves, n);
    let (program, program_n) = program
      .as_ref()
      .map(|p| euler::encode_programs(Some(p)))
      .unwrap_or_default();
    let (lift, has_lift, lift_n, lift_db, lift_fb, lift_x0) = euler::encode_lift(lift.as_ref());
    let (table_n, table_u0) = euler::table_terms(family, table);
    let (jump_law, jump_a, jump_b, jump_c) = sizes.map(|s| s.encode()).unwrap_or_default();
    let (gamma_law, g1_shape, g1_scale, g1_per, g2_shape, g2_scale, g2_per) =
      gammas.map(|g| g.encode()).unwrap_or_default();
    Self {
      params,
      x0,
      dt,
      family,
      components: arity.components() as u32,
      noises: arity.noises() as u32,
      key: philox::key(seed),
      n,
      curve,
      use_curve,
      use_jumps: jump_lambda.is_some().into(),
      jump_lambda: jump_lambda.unwrap_or_else(T::zero),
      jump_law,
      jump_a,
      jump_b,
      jump_c,
      step_first: step_first.into(),
      gamma_law,
      g1_shape,
      g1_scale,
      g1_per,
      g2_shape,
      g2_scale,
      g2_per,
      lift: lift.map(<[T]>::to_vec),
      has_lift,
      lift_n,
      lift_db,
      lift_fb,
      lift_x0,
      hist_slot: euler::history_slot(family, n),
      series_n: euler::series_terms(family, n, series),
      series_live: euler::series_live(family),
      table_n,
      table_u0,
      program,
      program_n,
    }
  }

  pub(super) fn planes(&self) -> usize {
    self.components as usize
  }

  pub(super) fn precision<R: CachedOut>(&self) -> &Inputs<R> {
    (self as &dyn Any)
      .downcast_ref()
      .expect("matching CUDA precision")
  }
}

/// Immutable allocations owned by one batch. No pointer survives a change of process or seed.
pub(super) struct Tables<R> {
  params: CudaSlice<R>,
  curve: Option<CudaSlice<R>>,
  lift: [Option<CudaSlice<R>>; 3],
  program: Option<CudaSlice<R>>,
}

impl<R: CachedOut> Inputs<R> {
  pub(super) fn upload(&self, stream: &Arc<CudaStream>) -> Result<Tables<R>> {
    let optional = |table: &[R], name| {
      (!table.is_empty())
        .then(|| stream.clone_htod(table).map_err(|e| driver_error(name, e)))
        .transpose()
    };
    Ok(Tables {
      params: stream
        .clone_htod(&self.params[..])
        .map_err(|e| driver_error("htod params", e))?,
      curve: optional(&self.curve, "curve")?,
      lift: [
        optional(&self.lift[0], "lift")?,
        optional(&self.lift[1], "lift")?,
        optional(&self.lift[2], "lift")?,
      ],
      program: optional(&self.program, "htod program")?,
    })
  }

  pub(super) fn launcher(&self, ordinal: usize) -> Result<Launcher> {
    let shape = Shape::new(
      families::Family::from_code(self.family).expect("a declared family"),
      self.use_jumps != 0 || self.jump_law != 0,
      self.gamma_law != 0,
    );
    ensure_kernels(ordinal, shape, R::REAL)
  }

  pub(super) fn launch(
    &self,
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    tables: &Tables<R>,
    dimensions: (u32, u32, u32),
    increments: Option<(&CudaSlice<R>, u32)>,
    d_out: &mut CudaSlice<R>,
  ) -> Result<()> {
    let use_incs = increments.map_or(0, |(_, streams)| streams);
    let (steps, paths, first_path) = dimensions;
    let sqrt_dt = self.dt.sqrt();
    // Disabled inputs are never read. Bind their const pointers to an existing allocation.
    let unused = &tables.params;
    let d_incs = increments.map_or(unused, |(slice, _)| slice);
    // SAFETY: this is the ordered signature of CUDA_HEADER. Every table lives through
    // submission, and the launcher selects the kernel compiled for R and this family.
    unsafe {
      stream
        .launch_builder(func)
        .arg(&mut *d_out)
        .arg(&tables.params)
        .arg(&self.family)
        .arg(&self.components)
        .arg(&self.noises)
        .arg(&self.x0[0])
        .arg(&self.x0[1])
        .arg(&self.x0[2])
        .arg(&self.x0[3])
        .arg(&self.dt)
        .arg(&sqrt_dt)
        .arg(&self.key[0])
        .arg(&self.key[1])
        .arg(&steps)
        .arg(&paths)
        .arg(&first_path)
        .arg(d_incs)
        .arg(&use_incs)
        .arg(tables.curve.as_ref().unwrap_or(unused))
        .arg(&self.use_curve)
        .arg(&self.jump_lambda)
        .arg(&self.use_jumps)
        .arg(&self.jump_law)
        .arg(&self.jump_a)
        .arg(&self.jump_b)
        .arg(&self.jump_c)
        .arg(&self.step_first)
        .arg(&self.gamma_law)
        .arg(&self.g1_shape)
        .arg(&self.g1_scale)
        .arg(&self.g1_per)
        .arg(&self.g2_shape)
        .arg(&self.g2_scale)
        .arg(&self.g2_per)
        .arg(tables.lift[0].as_ref().unwrap_or(unused))
        .arg(tables.lift[1].as_ref().unwrap_or(unused))
        .arg(tables.lift[2].as_ref().unwrap_or(unused))
        .arg(&self.has_lift)
        .arg(&self.lift_n)
        .arg(&self.lift_db)
        .arg(&self.lift_fb)
        .arg(&self.lift_x0)
        .arg(&self.hist_slot)
        .arg(&self.series_n)
        .arg(&self.series_live)
        .arg(&self.table_n)
        .arg(&self.table_u0)
        .arg(tables.program.as_ref().unwrap_or(unused))
        .arg(&self.program_n)
        .launch(paths_config(paths))
        .map_err(|e| DeviceError::Launch(format!("euler_paths: {e}")))?;
    }
    Ok(())
  }
}

/// T is the public scalar, R the same scalar with cudarc's device bounds.
pub(super) fn host_slice<T: FloatExt, R: CachedOut>(data: &[R]) -> &[T] {
  assert_eq!(TypeId::of::<T>(), TypeId::of::<R>());
  // SAFETY: TypeId equality establishes identical scalar types and the borrow is unchanged.
  unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len()) }
}

pub(super) fn device_paths<T: FloatExt, O>(
  ordinal: usize,
  input: Inputs<T>,
  fgn: Option<FgnSpec<'_, T>>,
  first: usize,
  m: usize,
  seed: u64,
  finish: impl FnOnce(&[T], usize) -> O,
) -> Result<O> {
  if TypeId::of::<T>() == TypeId::of::<f64>() {
    run::<f64, _>(
      ordinal,
      input.precision(),
      fgn.as_ref(),
      first,
      m,
      seed,
      |data| finish(host_slice(data), input.planes()),
    )
  } else {
    run::<f32, _>(
      ordinal,
      input.precision(),
      fgn.as_ref(),
      first,
      m,
      seed,
      |data| finish(host_slice(data), input.planes()),
    )
  }
}

fn run<R: CachedOut + Precision, O>(
  ordinal: usize,
  input: &Inputs<R>,
  fgn: Option<&FgnSpec<'_, impl FloatExt>>,
  first: usize,
  m: usize,
  seed: u64,
  finish: impl FnOnce(&[R]) -> O,
) -> Result<O> {
  let use_incs = fgn.map_or(0, |spec| spec.streams as u32);
  let dimensions = launch_scalars(input.n, first, m, use_incs)?;
  let out_len = m
    .checked_mul(input.n)
    .and_then(|n| n.checked_mul(input.planes()))
    .ok_or_else(|| DeviceError::Launch("Euler output length overflow".into()))?;
  let incs = fgn
    .map(|spec| sample_device::<R>(spec, m, first, seed, ordinal))
    .transpose()?;
  let increments = incs.as_ref().map(|buf| (buf, use_incs));
  let Launcher {
    cache,
    streams: [stream, _],
    func,
  } = input.launcher(ordinal)?;
  let mut d_out = take_output::<R>(&mut cache.lock(), &stream, 0, out_len)?;
  let tables = input.upload(&stream)?;
  input.launch(&stream, &func, &tables, dimensions, increments, &mut d_out)?;
  let mut staging = take_staging::<R>(&mut cache.lock(), 0, out_len)?;
  staging.enqueue(&d_out, out_len)?;
  let out = finish(staging.wait()?);
  let mut kernels = cache.lock();
  return_output(&mut kernels, 0, d_out);
  return_staging(&mut kernels, 0, staging);
  Ok(out)
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;
  use crate::diffusion::gbm::Gbm;

  #[test]
  fn empty_system_skips_the_history_limit_and_keeps_all_reported_planes() {
    use crate::volatility::bergomi::Bergomi;
    use crate::volatility::rough_bergomi::RoughBergomi;

    let n = euler::HISTORY_SLOTS + 1;
    let process = RoughBergomi::<f32, _>::new(
      0.1,
      0.7,
      0.2,
      100.0,
      0.01,
      -0.5,
      n,
      Some(1.0),
      Deterministic::new(73),
    );
    let device = Cuda::new(usize::MAX);
    let paths = device.euler_system_kernel(&process, 0, 0, 91).unwrap();
    // Rough Bergomi reports only the spot and variance, omitting its convolution state.
    assert_eq!(paths.dim(), (2, 0, n));

    // The two-factor Bergomi kernel writes four planes even though the process returns two.
    let model = Bergomi::<f32, _>::new(
      0.5,
      0.04,
      100.0,
      0.0,
      -0.7,
      64,
      Some(1.0),
      Deterministic::new(73),
    );
    let paths = device.euler_system_kernel(&model, 0, 0, 91).unwrap();
    assert_eq!(paths.dim(), (4, 0, 64));
  }

  #[test]
  fn scalar_inputs_keep_precision_and_reject_wrapped_offsets_before_device_access() {
    let gbm = Gbm::<f32, _>::new(0.05, 0.2, 17, 100.0, Some(1.0), Deterministic::new(73));
    let input = Inputs::from_process(&gbm, 91);
    assert_eq!((input.family, input.params), gbm.euler_spec().encode());
    assert!(input.program.is_empty() && input.curve.is_empty());
    assert!(input.lift.iter().all(Vec::is_empty));
    assert_eq!(input.key, philox::key(91));
    assert_eq!(input.x0, gbm.initial_state());
    assert_eq!(input.dt, gbm.time_step());
    assert_eq!((input.n, input.planes(), input.noises), (17, 1, 1));
    let result = device_paths(usize::MAX, input, None, u32::MAX as usize, 1, 91, |_, _| ());
    assert!(matches!(result, Err(DeviceError::Launch(msg)) if msg.contains("first_path")));
  }
}

#[cfg(test)]
mod probe;
