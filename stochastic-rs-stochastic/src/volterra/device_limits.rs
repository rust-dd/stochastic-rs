use ndarray::Array1;
use ndarray::array;
use ndarray::s;
use stochastic_rs_core::simd_rng::Deterministic;

use super::GaussianPolynomialVolatility;
use super::SumOfExponentials;
use super::VolterraSquareRoot;
use crate::euler::EulerCoefficients;
use crate::euler::LIFT_SLOTS;
use crate::euler::VolatilitySpec;
use crate::euler::encode_lift;
use crate::traits::ProcessExt;

type Kernel = SumOfExponentials<f32>;

fn kernel(degree: usize) -> Kernel {
  Kernel::new(
    Array1::linspace(0.1, 2.0, degree),
    Array1::from_elem(degree, 1.0 / degree as f32),
  )
}

fn root(degree: usize) -> VolterraSquareRoot<f32, Kernel, Deterministic> {
  VolterraSquareRoot::new(
    kernel(degree),
    1.2,
    0.04,
    0.3,
    9,
    0.05,
    Some(0.25),
    Deterministic::new(51),
  )
}

fn polynomial(degree: usize) -> GaussianPolynomialVolatility<f32, Kernel, Deterministic> {
  GaussianPolynomialVolatility::new(
    kernel(degree),
    array![0.4, 0.1],
    9,
    Some(0.25),
    Deterministic::new(51),
  )
}

fn check_launch(model: &impl EulerCoefficients<f32>, degree: usize) {
  if model.device_ready() {
    let _ = model.euler_spec();
    let (tables, enabled, count, ..) = encode_lift(model.lift_spec().as_ref());
    assert_eq!((enabled, count as usize), (1, degree));
    assert!(tables.iter().all(|table| table.len() == degree));
  }
  assert_eq!(model.device_ready(), degree <= LIFT_SLOTS);
  assert!(model.sample().iter().all(|x| x.is_finite()));
}

#[test]
fn the_square_root_lift_respects_the_launch_limit_after_replacement() {
  for degree in [LIFT_SLOTS, LIFT_SLOTS + 1] {
    check_launch(&root(degree), degree);
    let other = if degree == LIFT_SLOTS {
      degree + 1
    } else {
      degree - 1
    };
    check_launch(&root(other).with_kernel(kernel(degree)), degree);
  }
}

#[test]
fn the_gaussian_polynomial_lift_respects_both_launch_limits() {
  for degree in [LIFT_SLOTS, LIFT_SLOTS + 1] {
    check_launch(&polynomial(degree), degree);
    let other = if degree == LIFT_SLOTS {
      degree + 1
    } else {
      degree - 1
    };
    check_launch(&polynomial(other).with_kernel(kernel(degree)), degree);
  }
  let long = polynomial(LIFT_SLOTS).with_coefficients(Array1::ones(9));
  assert!(!long.device_ready());
  assert!(long.sample().iter().all(|x| x.is_finite()));
  check_launch(&long.with_coefficients(Array1::ones(8)), LIFT_SLOTS);
}

#[test]
fn a_strided_polynomial_uses_logical_coefficient_order_on_the_host_and_in_the_launch() {
  let coefficients = array![3., 10., 2., 11., 1.].slice_move(s![..;-2]);
  assert!(coefficients.as_slice().is_none());
  let changed = polynomial(3).with_coefficients(coefficients);
  let fresh = polynomial(3).with_coefficients(array![1., 2., 3.]);
  assert_eq!(changed.evaluate_polynomial(2.), 17.);
  assert_eq!(changed.sample(), fresh.sample());
  assert_eq!(
    changed.euler_spec(),
    VolatilitySpec::GaussianPolynomialVolatility {
      coefficients: [1., 2., 3., 0., 0., 0., 0., 0.],
    }
    .into()
  );
}

#[cfg(metal_backend)]
#[test]
fn oversize_lifts_follow_the_cpu_stream_before_any_device_draw() {
  use crate::device::Metal;

  fn compare(cpu: &impl EulerCoefficients<f32>, device: &impl EulerCoefficients<f32>) {
    assert!(!device.device_ready());
    assert_eq!(device.sample(), cpu.sample());
    assert_eq!(device.try_sample().unwrap(), cpu.sample());
    assert_eq!(device.sample_par(3), cpu.sample_par(3));
    assert_eq!(device.try_sample_par(3).unwrap(), cpu.sample_par(3));
    assert_eq!(device.sample_map(3, |p| p[8]), cpu.sample_map(3, |p| p[8]));
    assert_eq!(
      device.sample_map_view(3, |p| p[8]),
      cpu.sample_map_view(3, |p| p[8])
    );
  }

  let cpu = root(LIFT_SLOTS + 1);
  let on_device = root(LIFT_SLOTS)
    .with_backend(Metal::new(usize::MAX))
    .with_kernel(kernel(LIFT_SLOTS + 1));
  compare(&cpu, &on_device);
  assert_eq!(cpu.seed().current(), on_device.seed().current());

  let cpu = polynomial(LIFT_SLOTS + 1);
  let on_device = polynomial(LIFT_SLOTS)
    .with_backend(Metal::new(usize::MAX))
    .with_kernel(kernel(LIFT_SLOTS + 1));
  compare(&cpu, &on_device);
  assert_eq!(cpu.seed().current(), on_device.seed().current());
}
