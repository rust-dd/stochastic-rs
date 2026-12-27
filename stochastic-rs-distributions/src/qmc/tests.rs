use stochastic_rs_core::simd_rng::Deterministic;

use super::HaltonSeq;
use super::SobolSeq;

#[test]
fn irregular_chunks_match_whole_matrices() {
  macro_rules! check {
    ($seq:expr, $t:ty) => {{
      let seq = $seq;
      let d = seq.n_dims();
      let expected = seq.sample::<$t>(257);
      let mut buf = vec![<$t>::NAN; 257 * d + 2];
      let mut start = 0;
      for end in [0, 1, 3, 8, 15, 16, 17, 31, 63, 64, 65, 77, 128, 255, 257] {
        seq.fill_from(start, &mut buf[1 + start * d..1 + end * d]);
        start = end;
      }
      assert!(buf[0].is_nan() && buf[257 * d + 1].is_nan());
      for (a, b) in buf[1..].iter().zip(&expected) {
        assert_eq!(a.to_bits(), b.to_bits());
      }
    }};
  }

  for d in [1, 3, 8, 17, 40] {
    check!(HaltonSeq::new(d), f32);
    check!(HaltonSeq::new(d), f64);
  }
  for d in [1, 3, 8, 63, 64, 65, 129, 513] {
    check!(SobolSeq::new(d), f32);
    check!(SobolSeq::new(d), f64);
    check!(SobolSeq::scrambled(d, &Deterministic::new(73)), f32);
    check!(SobolSeq::scrambled(d, &Deterministic::new(73)), f64);
  }
}

#[test]
fn halton_can_skip_large_indices_without_generating_a_prefix() {
  let seq = HaltonSeq::new(2);
  let mut points = [0.0f64; 4];
  seq.fill_from((1 << 30) - 1, &mut points);
  assert_eq!(points[0], 2.0f64.powi(-31));
  assert_eq!(points[2], 0.5 + 2.0f64.powi(-31));
  seq.fill_from::<f32>(usize::MAX, &mut []);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn sobol_wraps_at_the_end_of_the_32_bit_net() {
  for seq in [
    SobolSeq::new(5),
    SobolSeq::scrambled(5, &Deterministic::new(9)),
  ] {
    let n = 1usize << 32;
    let mut at_end = [0.0f64; 20];
    seq.fill_from(n - 2, &mut at_end);
    let first = seq.sample::<f64>(2);
    assert_eq!(&at_end[10..], first.as_slice().unwrap());
    if !seq.is_scrambled() {
      assert_eq!(at_end[0], 2.0f64.powi(-32));
      assert_eq!(&at_end[5..10], &[0.; 5]);
    }
    let mut after = [0.0f64; 10];
    seq.fill_from(n, &mut after);
    assert_eq!(&after, first.as_slice().unwrap());
  }
}

#[test]
#[should_panic(expected = "whole points")]
fn sobol_rejects_partial_points() {
  SobolSeq::new(3).fill_from(0, &mut [0.0f32; 5]);
}

#[test]
#[should_panic(expected = "whole points")]
fn halton_rejects_partial_points() {
  HaltonSeq::new(3).fill_from(0, &mut [0.0f32; 5]);
}

#[test]
#[should_panic(expected = "point index overflow")]
fn rejects_an_overflowing_index() {
  HaltonSeq::new(1).fill_from(usize::MAX, &mut [0.0f64]);
}

#[test]
fn halton_first_coordinate_preserves_digit_order() {
  let seq = HaltonSeq::new(1);
  let mut points = [0.0f64; 17];
  for offset in [0, 29, 1000, usize::MAX / 3, usize::MAX - points.len()] {
    seq.fill_from(offset, &mut points);
    for (i, &x) in points.iter().enumerate() {
      let mut index = offset + i + 1;
      let mut f = 0.5;
      let mut expected = 0.0f64;
      while index > 0 {
        expected += (index & 1) as f64 * f;
        index >>= 1;
        f *= 0.5;
      }
      assert_eq!(x.to_bits(), expected.min(1.0_f64.next_down()).to_bits());
    }
  }
}

#[test]
fn rounding_does_not_close_the_upper_endpoint() {
  let mut h = [0.0_f32];
  let mut s = [0.0_f32];
  HaltonSeq::new(1).fill_from(33_554_430, &mut h);
  SobolSeq::new(1).fill_from(22_369_620, &mut s);
  assert_eq!(h, [1.0_f32.next_down()]);
  assert_eq!(s, [1.0_f32.next_down()]);
  #[cfg(target_pointer_width = "64")]
  {
    let mut x = [0.0_f64];
    HaltonSeq::new(1).fill_from((1usize << 54) - 2, &mut x);
    assert_eq!(x, [1.0_f64.next_down()]);
  }
}
