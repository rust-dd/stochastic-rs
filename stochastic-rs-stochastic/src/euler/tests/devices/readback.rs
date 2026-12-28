use super::*;
use crate::diffusion::gbm_ih::GbmIh;
use crate::volatility::bergomi::Bergomi;

fn changed_inputs<K: EulerKernel<f32>>(device: &K) {
  let mut first = None;
  for (mu, sigma) in [(0.01, 0.1), (0.03, 0.17), (0.01, 0.1)] {
    let curve = Array1::from_shape_fn(32, |i| sigma + i as f32 * 0.001);
    let p = GbmIh::new(
      mu,
      sigma,
      33,
      Some(100.0),
      Some(1.0),
      Some(curve),
      Deterministic::new(1),
    );
    let whole = device.euler_kernel(&p, 0, 17, 7).unwrap();
    let chunked = device.euler_kernel_batch(&p, 17, 7).unwrap();
    assert_eq!(whole, chunked);
    match &first {
      None => first = Some(whole),
      Some(reference) if mu == 0.01 => assert_eq!(&whole, reference),
      Some(reference) => assert_ne!(&whole, reference),
    }
  }
}

fn system_readback<K: EulerKernel<f32>>(device: &K) {
  let p = Bergomi::new(
    0.5,
    0.04,
    100.0,
    0.0,
    -0.7,
    33,
    Some(1.0),
    Deterministic::new(3),
  );
  let whole = device.euler_system_kernel(&p, 0, 17, 7).unwrap();
  assert_eq!(whole.dim(), (4, 17, 33));
  let chunked = device.euler_system_batch(&p, 17, 7).unwrap();
  assert_eq!(chunked, whole);
  device
    .euler_system_kernel_lend(&p, 3, 5, 7, |view| {
      assert_eq!(view, whole.slice(ndarray::s![.., 3..8, ..]));
      let nested = device.euler_system_kernel(&p, 0, 7, 9).unwrap();
      assert_ne!(nested[[0, 0, 32]], view[[0, 0, 32]]);
      assert_eq!(view, whole.slice(ndarray::s![.., 3..8, ..]));
    })
    .unwrap();
  device
    .euler_system_kernel_lend(&p, 0, 0, 7, |view| {
      assert_eq!(view.dim(), (4, 0, 33));
    })
    .unwrap();
}

#[cfg(metal_backend)]
#[test]
fn metal_readback_preserves_all_planes_and_outer_rental() {
  let device = crate::device::Metal::default().with_batch_budget(33 * 4 * 3);
  changed_inputs(&device);
  system_readback(&device);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_reads_the_current_batch_inputs_and_lends_all_planes() {
  let device = crate::device::Cuda::default().with_batch_budget(33 * 4 * 3);
  changed_inputs(&device);
  system_readback(&device);
}
