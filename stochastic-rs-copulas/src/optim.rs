//! The crate's derivative-free solvers: a Nelder–Mead simplex for the two-parameter fits
//! (Nelder & Mead 1965; Lagarias, Reeds, Wright & Wright 1998 parameters) and Brent's `localmin`.
//!
//! Reference: Brent (1973), ch. 5: eqs. (4.1)–(4.2), procedure `localmin`, §8, pp. 79–80.
//! Reference: Brent (1973) errata, <https://maths-people.anu.edu.au/~brent/pub/pub011.html>

use stochastic_rs_distributions::RealExt;
use stochastic_rs_distributions::brent::MACHEPS;

/// Brent's `√macheps`, the `eps` he recommends for `localmin`: a smooth minimum is located to that
/// relative precision only.
pub(crate) const SQRT_MACHEPS: f64 = 1.053_671_212_772_350_9e-8;

/// Brent's `localmin`: `(x, f(x))` at a minimum of a δ-unimodal `f` on `(a, b)` within `3 tol`,
/// `tol = eps |x| + t > δ`, never at `a` or `b`; panics unless `eps ≥ 2 macheps` and `t > 0`.
pub(crate) fn localmin(
  a: f64,
  b: f64,
  eps: f64,
  t: f64,
  mut f: impl FnMut(f64) -> f64,
) -> (f64, f64) {
  assert!(
    eps.is_finite() && eps >= 2.0 * MACHEPS,
    "eps must satisfy `eps.is_finite() && eps >= 2.0 * MACHEPS`, got eps = {eps:?}"
  );
  // At `t = 0` a minimum at `x = 0` leaves `tol = 0`, and the steps never shrink below it.
  assert!(
    t.is_finite() && t > 0.0,
    "t must satisfy `t.is_finite() && t > 0.0`, got t = {t:?}"
  );
  let (mut a, mut b) = (a, b);
  let c = 0.5 * (3.0 - 5.0_f64.sqrt());
  let mut x = a + c * (b - a);
  let (mut v, mut w) = (x, x);
  let (mut d, mut e) = (0.0_f64, 0.0_f64);
  let mut fx = f(x);
  let (mut fv, mut fw) = (fx, fx);
  loop {
    let m = 0.5 * (a + b);
    let tol = eps * x.abs() + t;
    let t2 = 2.0 * tol;
    if (x - m).abs() > t2 - 0.5 * (b - a) {
      let (mut p, mut q, mut r) = (0.0, 0.0, 0.0);
      if e.abs() > tol {
        r = (x - w) * (fx - fv);
        q = (x - v) * (fx - fw);
        p = (x - v) * q - (x - w) * r;
        q = 2.0 * (q - r);
        if q > 0.0 {
          p = -p;
        } else {
          q = -q;
        }
        r = e;
        e = d;
      }
      // Brent's errata correct the printed `p < q × (a − x)` to `p > q × (a − x)`, as his FORTRAN
      // has it.
      if p.abs() < (0.5 * q * r).abs() && p > q * (a - x) && p < q * (b - x) {
        d = p / q;
        let u = x + d;
        if u - a < t2 || b - u < t2 {
          d = if x < m { tol } else { -tol };
        }
      } else {
        let far = if x < m { b } else { a };
        e = far - x;
        d = c * e;
      }
      let step = if d.abs() >= tol {
        d
      } else if d > 0.0 {
        tol
      } else {
        -tol
      };
      let u = x + step;
      let fu = f(u);
      if fu <= fx {
        if u < x {
          b = x;
        } else {
          a = x;
        }
        (v, fv, w, fw, x, fx) = (w, fw, x, fx, u, fu);
      } else {
        if u < x {
          a = u;
        } else {
          b = u;
        }
        if fu <= fw || w == x {
          (v, fv, w, fw) = (w, fw, u, fu);
        } else if fu <= fv || v == x || v == w {
          (v, fv) = (u, fu);
        }
      }
    } else {
      return (x, fx);
    }
  }
}

/// Minimises `f` from `start` over a simplex of initial `steps`; returns the best vertex after
/// `max_iter` iterations or once the simplex spread falls below `tolerance`.
pub(crate) fn nelder_mead(
  f: impl Fn(&[f64]) -> f64,
  start: &[f64; 2],
  steps: &[f64; 2],
  max_iter: usize,
  tolerance: f64,
) -> [f64; 2] {
  let vertex = |x: [f64; 2]| (x, f(&x));
  let mut simplex = [
    vertex(*start),
    vertex([start[0] + steps[0], start[1]]),
    vertex([start[0], start[1] + steps[1]]),
  ];
  for _ in 0..max_iter {
    // Stable ordering selects the same worst point when two costs tie.
    simplex.sort_by(|a, b| a.1.nan_last(&b.1));
    let [(best, low), (middle, mid), (worst, high)] = simplex;
    let spread = [middle, worst]
      .iter()
      .flat_map(|point| point.iter().zip(&best))
      .map(|(x, b)| (x - b).abs())
      .fold(0.0, f64::max_or_nan);
    if spread < tolerance && (high - low).abs() < tolerance {
      break;
    }
    let center = [(best[0] + middle[0]) / 2.0, (best[1] + middle[1]) / 2.0];
    let towards = |p: [f64; 2], scale: f64| {
      vertex(std::array::from_fn(|i| {
        center[i] + scale * (p[i] - center[i])
      }))
    };
    let reflect = vertex(std::array::from_fn(|i| center[i] + (center[i] - worst[i])));
    if reflect.1 < low {
      let expand = towards(reflect.0, 2.0);
      simplex[2] = if expand.1 < reflect.1 {
        expand
      } else {
        reflect
      };
    } else if reflect.1 < mid {
      simplex[2] = reflect;
    } else {
      let contract = towards(if reflect.1 < high { reflect.0 } else { worst }, 0.5);
      if contract.1 < high.min(reflect.1) {
        simplex[2] = contract;
      } else {
        for (point, cost) in &mut simplex[1..] {
          for i in 0..2 {
            point[i] = best[i] + 0.5 * (point[i] - best[i]);
          }
          *cost = f(point);
        }
      }
    }
  }
  simplex
    .into_iter()
    .min_by(|a, b| a.1.nan_last(&b.1))
    .unwrap()
    .0
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn sqrt_macheps_is_the_root_of_macheps() {
    assert_eq!(SQRT_MACHEPS, MACHEPS.sqrt());
  }

  /// Parabolic interpolation lands on a parabola's vertex at once; with the printed
  /// `p < q × (a − x)` it took 39 evaluations.
  #[test]
  fn localmin_steps_onto_a_parabolas_vertex() {
    let mut evaluations = 0;
    let (x, fx) = localmin(0.0, 3.0, SQRT_MACHEPS, 1e-10, |x| {
      evaluations += 1;
      (x - 1.5) * (x - 1.5)
    });
    assert!((x - 1.5).abs() <= 1e-12 && fx <= 1e-24, "{x} {fx}");
    assert!(evaluations <= 6, "{evaluations} evaluations");
  }

  /// `x³ − 2x − 5` has its minimum at `√(2/3)` on `(0, 1)`, which `localmin` finds within `3 tol`
  /// (Brent ch. 5, §4).
  #[test]
  fn localmin_finds_an_interior_minimum_within_three_tolerances() {
    let t = 1e-10;
    let (x, _) = localmin(0.0, 1.0, SQRT_MACHEPS, t, |x| x * (x * x - 2.0) - 5.0);
    let tol = SQRT_MACHEPS * x.abs() + t;
    assert!((x - (2.0_f64 / 3.0).sqrt()).abs() <= 3.0 * tol, "{x}");
  }

  #[test]
  #[should_panic(expected = "t must satisfy `t.is_finite() && t > 0.0`, got t = 0.0")]
  fn localmin_refuses_no_absolute_tolerance() {
    localmin(0.0, 1.0, SQRT_MACHEPS, 0.0, |x| (x - 0.5) * (x - 0.5));
  }

  #[test]
  #[should_panic(expected = "t must satisfy `t.is_finite() && t > 0.0`, got t = NaN")]
  fn localmin_refuses_a_nan_absolute_tolerance() {
    localmin(0.0, 1.0, SQRT_MACHEPS, f64::NAN, |x| (x - 0.5) * (x - 0.5));
  }

  #[test]
  #[should_panic(
    expected = "eps must satisfy `eps.is_finite() && eps >= 2.0 * MACHEPS`, got eps = 1.1102230246251565e-16"
  )]
  fn localmin_refuses_a_relative_tolerance_below_twice_macheps() {
    localmin(0.0, 1.0, MACHEPS, 1e-10, |x| (x - 0.5) * (x - 0.5));
  }

  #[test]
  #[should_panic(
    expected = "eps must satisfy `eps.is_finite() && eps >= 2.0 * MACHEPS`, got eps = NaN"
  )]
  fn localmin_refuses_a_nan_relative_tolerance() {
    localmin(0.0, 1.0, f64::NAN, 1e-10, |x| (x - 0.5) * (x - 0.5));
  }

  /// A minimum at an end is approached from inside, to within `2 tol`, and `f` is never evaluated
  /// at either end.
  #[test]
  fn localmin_stays_inside_its_interval() {
    let t = 1e-6;
    let mut outside = false;
    let (x, _) = localmin(0.0, 1.0, SQRT_MACHEPS, t, |x| {
      outside |= x <= 0.0 || x >= 1.0;
      x
    });
    assert!(
      !outside && x > 0.0 && x <= 2.0 * (SQRT_MACHEPS * x + t),
      "{x}"
    );
  }

  #[test]
  fn finds_the_minimum_of_a_rosenbrock_valley() {
    let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
    let best = nelder_mead(f, &[-1.2, 1.0], &[0.5, 0.5], 5000, 1e-12);
    assert!(
      (best[0] - 1.0).abs() < 1e-4 && (best[1] - 1.0).abs() < 1e-4,
      "{best:?}"
    );
  }

  #[test]
  fn equal_costs_preserve_vertex_order_and_shrink_evaluations() {
    let calls = std::cell::RefCell::new(Vec::new());
    let objective = |x: &[f64]| {
      calls.borrow_mut().push([x[0], x[1]]);
      1.0
    };
    let best = nelder_mead(objective, &[0.0, 0.0], &[2.0, 4.0], 1, 1e-10);
    assert_eq!(best, [0.0, 0.0]);
    assert_eq!(
      *calls.borrow(),
      [
        [0.0, 0.0],
        [2.0, 0.0],
        [0.0, 4.0],
        [2.0, -4.0],
        [0.5, 2.0],
        [1.0, 0.0],
        [0.0, 2.0]
      ]
    );
  }
}
