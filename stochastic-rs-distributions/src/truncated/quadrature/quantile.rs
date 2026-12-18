//! The quantile: the panels walked from the end nearer the level, then Newton inside the one that
//! holds it.

use std::ops::ControlFlow;
use std::sync::OnceLock;

use super::CLIP;
use super::Kernel;
use super::Point;
use super::Sum;
use super::Truncation;
use super::Walked;
use super::clip;
use super::panels::Cut;
use super::panels::Panel;
use super::panels::span;
use super::singular::Frame;
use super::zone::ZONE_MASS;

/// Adjacent levels share a tangent, dQ/dp = 1/pdf(Q), to avoid independently rounded Newton
/// steps. Each interval spans at most 2⁻⁴⁰ of the smaller tail.
pub(in crate::truncated) fn interpolate(
  law: &impl crate::traits::DistributionExt,
  p: f64,
  solve: impl Fn(f64) -> Option<f64>,
) -> Option<f64> {
  const MASK: u64 = (1 << 12) - 1;

  let tail = if p > 0.5 { 1.0 - p } else { p };
  if !tail.is_normal() || tail.to_bits() & MASK == 0 {
    return solve(p);
  }
  let a = f64::from_bits(tail.to_bits() & !MASK);
  let b = f64::from_bits((tail.to_bits() | MASK) + 1);
  let (l, r) = if p > 0.5 { (1.0 - b, 1.0 - a) } else { (a, b) };
  let (near, far) = if p - l <= r - p { (l, r) } else { (r, l) };
  let width = far - near;
  let x = solve(near)?;
  let f = law.pdf(x)?;
  let rise = width / f;
  if !f.is_normal() || !rise.is_finite() {
    return solve(p);
  }
  // With only a few ulps between the answers, rounding the tangents can make them cross.
  if rise.abs() <= 64.0 * f64::EPSILON * x.abs() {
    let y = solve(far)?;
    return Some(((p - near) / width).mul_add(y - x, x));
  }
  // A deep minimum between two singular endpoints can span most of the support in one
  // probability step. Use direct inversion whenever the density varies across the interval.
  let end = law.pdf(x + rise)?;
  if !end.is_finite() || (end - f).abs() > f64::EPSILON.sqrt() * f {
    return solve(p);
  }
  let edge = width * (15.0 / 32.0);
  if (p - near).abs() <= edge.abs() {
    return Some(x + (p - near) / f);
  }
  // A linear join over the middle 1/16 absorbs rounding at the two anchors.
  let y = solve(far)?;
  let g = law.pdf(y)?;
  let (u, v) = (x + edge / f, y - edge / g);
  if !g.is_normal() || (v - u).signum() != width.signum() {
    return solve(p);
  }
  let t = ((p - near) - edge) / (width / 16.0);
  Some(t.mul_add(v - u, u))
}

impl<K: Kernel> Truncation<K> {
  /// Above ½ the level is walked from `up`, so `1 − p` keeps the digits a level next to 1 has; that
  /// walk is recorded on the first such level, in `upper`.
  pub(super) fn invert(&self, p: f64, upper: &OnceLock<Box<Walked>>) -> Point {
    if (0.25..=0.75).contains(&p)
      && let Some(t) = self.flat_quantile(p)
    {
      return Point::Mid {
        centre: self.centre,
        width: self.width,
        t,
      };
    }
    if p > 0.5 {
      let upper = upper.get_or_init(|| Box::new(self.record(true)));
      return self.seek(upper, (1.0 - p) * self.m0 - self.tail_up, false);
    }
    let want = p * self.m0 - self.tail_lo;
    if want < ZONE_MASS
      && let Some(point) = self.zone_quantile(p)
    {
      return point;
    }
    if want > 0.0 {
      return self.seek(&self.lower, want, true);
    }
    // Below the clip: from where the kernel is `e^{−CLIP}` below `p` times its reference value,
    // every value taken relative to the kernel there, so no node underflows.
    let start = clip(&self.kernel, self.centre, self.a, self.lo, p.ln() - CLIP);
    let shift = self
      .kernel
      .ln_rel(start.x, span(self.centre, start), start.branch());
    let want = (p.ln() + self.m0.ln() - shift).exp();
    self.locate(start, self.a, want, true, shift)
  }

  /// The point of `[l, r]` with `want` of the mass beyond the end `from_lo` names, values relative
  /// to `e^{shift}`: the panels walked from that end, then Newton in the one that holds it.
  fn locate(&self, l: Cut, r: Cut, want: f64, from_lo: bool, shift: f64) -> Point {
    let mut acc = Sum::default();
    let mut hit = None;
    let _ = self.walk(l, r, !from_lo, |panel| {
      let mass = self.panel_mass(&panel, shift);
      hit = Some((panel, (want - acc.hi) - acc.lo, mass));
      acc.add(mass);
      if acc.value() >= want {
        ControlFlow::Break(())
      } else {
        ControlFlow::Continue(())
      }
    });
    match hit {
      Some((panel, rest, mass)) => self.solve_in(panel, rest, mass, from_lo, shift),
      None if from_lo => Point::From(l),
      None => Point::From(r),
    }
  }

  /// `locate` on `[a, b]` from the masses a walk of it recorded, the same panels in the same order.
  fn seek(&self, walked: &Walked, want: f64, from_lo: bool) -> Point {
    debug_assert!(
      self.tails,
      "an engine summed for its mass alone holds no record"
    );
    match walked.reaching(want) {
      Some((panel, rest, mass)) => self.solve_in(panel, rest, mass, from_lo, 0.0),
      None if from_lo => Point::From(self.a),
      None => Point::From(self.b),
    }
  }

  fn solve_in(&self, panel: Panel, want: f64, mass: f64, from_lo: bool, shift: f64) -> Point {
    match panel.singular {
      Some(e) => self.solve_singular(&panel, e, want, mass, from_lo, shift),
      None => self.solve(panel, want, mass, from_lo, shift),
    }
  }

  /// Newton in the offset `d` along the singular panel's `q` from the end the walk starts at,
  /// relative in `d`, so a level whose point lies deep beside either end keeps its digits.
  fn solve_singular(
    &self,
    panel: &Panel,
    e: f64,
    want: f64,
    mass: f64,
    from_lo: bool,
    shift: f64,
  ) -> Point {
    let shift = shift + self.scale;
    let frame = Frame::of(panel, e);
    let ln_jacobian = frame.ln_jacobian() - self.width.ln();
    // Walked into from the branch point's side the panel's mass grows from its near end, from the
    // other side from far.
    let from_near = from_lo == (frame.sign > 0.0);
    let (qa, qb) = if from_near {
      (frame.q_near, frame.q_far())
    } else {
      (frame.q_far(), frame.q_near)
    };
    let dir = if qb > qa { 1.0 } else { -1.0 };
    let frac = want / mass;
    let frac = if frac.is_finite() {
      frac.clamp(0.0, 1.0)
    } else {
      0.5
    };
    let (mut lb, mut rb) = (0.0, (qb - qa).abs());
    let mut d = rb * frac;
    for _ in 0..100 {
      let mut part = 0.0;
      self.singular_nodes(panel, e, 0, Some((qa, dir * d)), |w, ln_v, _, _| {
        part += w * (ln_v - shift).exp();
      });
      let f = part - want;
      if f == 0.0 {
        break;
      }
      if f > 0.0 {
        rb = d;
      } else {
        lb = d;
      }
      let q = qa + dir * d;
      let slope = (ln_jacobian + self.singular_point(panel.origin, &frame, q).0 - shift).exp();
      let mut next = d - f / slope;
      if !(lb..=rb).contains(&next) {
        next = 0.5 * (lb + rb);
      }
      let done = (next - d).abs() <= 4.0 * f64::EPSILON * next.max(f64::MIN_POSITIVE);
      d = next;
      if done {
        break;
      }
    }
    frame.point(panel.origin, from_near, (qa, dir * d))
  }

  /// Newton on the panel's partial mass in the offset `t` from its origin, bisecting when a step
  /// leaves the panel; the point rounds once, so a sub-ulp panel lands on its level's double.
  fn solve(&self, panel: Panel, want: f64, mass: f64, from_lo: bool, shift: f64) -> Point {
    let (mut lb, mut rb) = (panel.l, panel.r);
    let frac = want / mass;
    let frac = if frac.is_finite() {
      frac.clamp(0.0, 1.0)
    } else {
      0.5
    };
    let to_centre = span(panel.origin, self.centre);
    let at = |t: f64| {
      let branch = panel.origin.shifted(t).branch();
      self
        .kernel
        .ln_rel(panel.origin.plus(t), t - to_centre, branch)
    };
    // The start inverts the panel's exponential model, its decay read from the kernel at the two
    // ends.
    let decay = at(panel.l) - at(panel.r);
    let span = if from_lo { decay } else { -decay };
    let v = if span.is_finite() && span.abs() > 1e-8 {
      let share = frac * -(-span).exp_m1();
      -(-share).ln_1p() / span
    } else {
      frac
    };
    let v = if v.is_finite() {
      v.clamp(0.0, 1.0)
    } else {
      frac
    };
    let width = panel.r - panel.l;
    let mut t = if from_lo {
      panel.l + width * v
    } else {
      panel.r - width * v
    };
    for _ in 0..100 {
      let f = self.partial(&panel, t, from_lo, shift) - want;
      if f == 0.0 {
        break;
      }
      if (f > 0.0) == from_lo {
        rb = t;
      } else {
        lb = t;
      }
      let slope = (at(t) - shift - self.scale).exp() / self.width;
      let mut next = t - if from_lo { f / slope } else { -f / slope };
      if !(lb..=rb).contains(&next) {
        next = 0.5 * (lb + rb);
      }
      // Its digits are relative to the end it is measured from, and no finer than a quarter ulp of
      // the point.
      let near = if from_lo {
        next - panel.l
      } else {
        panel.r - next
      };
      let x = panel.origin.plus(next);
      let done = (next - t).abs() <= (4.0 * f64::EPSILON * near).max(0.25 * (x.next_up() - x));
      t = next;
      if done {
        break;
      }
    }
    if K::FROM_POINT {
      Point::From(panel.origin.shifted(t))
    } else {
      Point::At(panel.origin.plus(t))
    }
  }

  /// `panel`'s mass from its near end to the offset `t`, one rule on the sub-panel the panel's
  /// budgets already cover.
  fn partial(&self, panel: &Panel, t: f64, from_lo: bool, shift: f64) -> f64 {
    let sub = if from_lo {
      Panel { r: t, ..*panel }
    } else {
      Panel { l: t, ..*panel }
    };
    self.panel_mass(&sub, shift)
  }
}
