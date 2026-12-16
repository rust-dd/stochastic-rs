use super::*;

fn zero_1d(_: f64) -> f64 {
  0.0
}

fn zero_2d(_: f64, _: f64) -> f64 {
  0.0
}

fn one_2d(_: f64, _: f64) -> f64 {
  1.0
}

fn tmax_2d(_: f64, t_max: f64) -> f64 {
  t_max
}

#[test]
fn the_output_names_its_slots() {
  let HjmPaths { r, p, f, .. } = Hjm::new(
    zero_1d as fn(f64) -> f64,
    zero_1d as fn(f64) -> f64,
    one_2d as fn(f64, f64) -> f64,
    zero_2d as fn(f64, f64) -> f64,
    one_2d as fn(f64, f64) -> f64,
    zero_2d as fn(f64, f64) -> f64,
    one_2d as fn(f64, f64) -> f64,
    16,
    Some(0.03),
    Some(1.0),
    Some(0.04),
    None,
    Unseeded,
  )
  .sample();
  assert_eq!((r.len(), p.len(), f.len()), (16, 16, 16));
}

#[test]
fn default_t_max_is_one() {
  let model = Hjm::new(
    zero_1d as fn(f64) -> f64,
    zero_1d as fn(f64) -> f64,
    tmax_2d as fn(f64, f64) -> f64,
    one_2d as fn(f64, f64) -> f64,
    zero_2d as fn(f64, f64) -> f64,
    zero_2d as fn(f64, f64) -> f64,
    zero_2d as fn(f64, f64) -> f64,
    3,
    Some(0.0),
    Some(0.0),
    Some(0.0),
    None,
    Unseeded,
  );

  let p = model.sample().p;
  assert!((p[1] - 0.5).abs() < 1e-12);
  assert!((p[2] - 1.0).abs() < 1e-12);
}

#[test]
fn repeated_fills_reuse_rows_and_replace_incompatible_grids() {
  use stochastic_rs_core::simd_rng::Deterministic;

  let a = (|t| t) as fn(f64) -> f64;
  let p = (|t, horizon| t + horizon) as fn(f64, f64) -> f64;
  let make = |n| {
    Hjm::new(
      a,
      a,
      p,
      p,
      p,
      p,
      p,
      n,
      Some(0.03),
      Some(1.0),
      Some(0.04),
      Some(1.5),
      Deterministic::new(73),
    )
  };
  let mut out = make(9).sample();
  for n in [33, 2, 65] {
    let (a, b) = (make(n), make(n));
    let (mut filling, mut fresh) = (a.sampler(), b.sampler());
    filling.sample_into(&mut out);
    assert_eq!(out, fresh.sample());
    let pointers = |x: &HjmPaths<f64>| [x.r.as_ptr(), x.p.as_ptr(), x.f.as_ptr()];
    let before = pointers(&out);
    for _ in 0..3 {
      out.r.fill(f64::NAN);
      out.p.fill(f64::NAN);
      out.f.fill(f64::NAN);
      filling.sample_into(&mut out);
      assert_eq!(out, fresh.sample());
      assert_eq!(pointers(&out), before);
    }
    out.p.invert_axis(ndarray::Axis(0));
    filling.sample_into(&mut out);
    assert_eq!(out, fresh.sample());
    assert!(out.p.is_standard_layout());
    assert_eq!(out.r.as_ptr(), before[0]);
    assert_eq!(out.f.as_ptr(), before[2]);
  }
}
