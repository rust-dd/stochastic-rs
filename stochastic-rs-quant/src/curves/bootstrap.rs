//! Yield curve bootstrapping: deposits at the short end, FRAs and futures in the middle, swaps
//! at the long end.
//!
//! $$
//! D(t) = \frac{1}{1 + r\\,\delta},\qquad D(t_2) = \frac{D(t_1)}{1 + R\\,\delta},\qquad
//! D(t_n) = \frac{D(t_0) - S\sum_{i=1}^{n-1}\delta_i\\,D(t_i)}{1 + S\\,\delta_n}
//! $$
//!
//! Reference: Hagan & West (2008), Wilmott Mag., May, 70–81
//! Reference: Ametrano & Bianchetti (2013), SSRN 2219548

#[cfg(test)]
mod ladders;
mod newton;
mod segment;
mod solve;
mod spec;
mod sweep;
mod validate;

pub use spec::BootstrapSpec;

pub(super) use solve::trial_node;

use self::segment::Segment;
use super::discount_curve::DiscountCurve;
use super::dual_curve;
use super::interpolation::interpolate_discount_factor;
use super::types::BootstrapInstrument;
use super::types::CurvePoint;
use super::types::InterpolationMethod;
use crate::QuantError;
use crate::traits::RealExt;

/// A curve with one pillar per instrument that reprices every quote. `InsufficientData` for no
/// instrument, `InvalidQuote` for one that gives no pillar, `Optimizer` where no curve is found.
pub fn bootstrap<T: RealExt>(spec: BootstrapSpec<'_, T>) -> Result<DiscountCurve<T>, QuantError> {
  bootstrap_numbered(spec, None)
}

/// [`bootstrap`], each error naming the instrument at `i` as quote `numbers[i]`.
pub(crate) fn bootstrap_numbered<T: RealExt>(
  spec: BootstrapSpec<'_, T>,
  numbers: Option<&[usize]>,
) -> Result<DiscountCurve<T>, QuantError> {
  let (mut points, order) = first_pass(spec, numbers)?;
  if !segment::is_local(spec.method) {
    let quotes = order
      .iter()
      .map(|&index| (&spec.instruments[index], number(numbers, index)))
      .collect::<Vec<_>>();
    // `2^10·ε` of a node: inside QuantLib's `1e-12` in `f64`, ten times a re-solve's jitter.
    let tolerance = T::from_f64_fast(1024.0) * T::machine_epsilon();
    let mut first = points.clone();
    if !sweep::settles(&mut points, &quotes, spec.discount, spec.method, tolerance) {
      points.copy_from_slice(&first);
      let solve = |nodes: &mut [CurvePoint<T>]| {
        newton::reprice_together(nodes, &quotes, spec.discount, spec.method, tolerance)
      };
      if let Err(error) = solve(&mut points) {
        // A kink can trap both Jacobians on one side. Restart from piecewise constant forwards,
        // keeping the requested interpolation for every Newton step and the final repricing.
        if spec.method != InterpolationMethod::MonotoneConvex {
          return Err(error);
        }
        let seed = BootstrapSpec {
          method: InterpolationMethod::LogLinearOnDiscountFactors,
          ..spec
        };
        (points, _) = first_pass(seed, numbers).map_err(|_| error)?;
        // The starts can lie on opposite sides of a region where Newton converges.
        // Save their midpoint in positive discount factors before Newton moves the nodes.
        for (a, b) in first.iter_mut().zip(&points) {
          a.discount_factor += (b.discount_factor - a.discount_factor) * T::from_f64_fast(0.5);
        }
        if let Err(error) = solve(&mut points) {
          solve(&mut first).map_err(|_| error)?;
          points = first;
        }
      }
    }
  }
  Ok(DiscountCurve::new(points, spec.method))
}

fn number(numbers: Option<&[usize]>, index: usize) -> usize {
  numbers.map_or(index, |numbers| numbers[index])
}

/// Each node solved past the pillars before it, in maturity order: the whole bootstrap of a local
/// method and the first pass of a global one. Returns the pillars and the quotes' order.
fn first_pass<T: RealExt>(
  spec: BootstrapSpec<'_, T>,
  numbers: Option<&[usize]>,
) -> Result<(Vec<CurvePoint<T>>, Vec<usize>), QuantError> {
  let BootstrapSpec {
    instruments,
    method,
    discount,
  } = spec;
  let number = |index: usize| number(numbers, index);
  if instruments.is_empty() {
    return Err(QuantError::InsufficientData {
      what: "instruments",
      needed: 1,
      got: 0,
    });
  }
  for (index, instrument) in instruments.iter().enumerate() {
    validate::check(number(index), instrument, discount.is_some())?;
  }
  let mut order = (0..instruments.len()).collect::<Vec<_>>();
  order.sort_by(|&a, &b| {
    instruments[a]
      .maturity()
      .nan_last(&instruments[b].maturity())
  });
  if let Some(pair) = order
    .windows(2)
    .find(|w| instruments[w[0]].maturity() == instruments[w[1]].maturity())
  {
    return Err(QuantError::InvalidQuote {
      index: number(pair[1]),
      reason: format!(
        "maturity must differ from quote {}'s, got maturity = {:?} for both",
        number(pair[0]),
        instruments[pair[1]].maturity()
      ),
    });
  }

  let mut points = Vec::<CurvePoint<T>>::with_capacity(order.len());
  for &index in &order {
    let instrument = &instruments[index];
    let discount_factor = quote_node(
      Place::Next(&points),
      instrument,
      discount,
      method,
      number(index),
    )?;
    points.push(CurvePoint {
      time: instrument.maturity(),
      discount_factor,
    });
  }
  Ok((points, order))
}

/// What a quote answers on a curve: its node past the pillars built so far, its node in its slot
/// of the whole curve with every other pillar held, or its miss on the whole curve as it stands.
#[derive(Clone, Copy)]
pub(in crate::curves) enum Place<'a, T: RealExt> {
  Next(&'a [CurvePoint<T>]),
  At(&'a [CurvePoint<T>], usize),
  Miss(&'a [CurvePoint<T>], usize),
}

/// The node that reprices `instrument` at `place`; `InvalidQuote` unless it is finite and positive.
fn quote_node<T: RealExt>(
  place: Place<'_, T>,
  instrument: &BootstrapInstrument<T>,
  discount: Option<&DiscountCurve<T>>,
  method: InterpolationMethod,
  quote: usize,
) -> Result<T, QuantError> {
  let discount_factor = answer(place, instrument, discount, method, quote)?;
  if discount_factor.is_finite() && discount_factor > T::zero() {
    Ok(discount_factor)
  } else {
    Err(QuantError::InvalidQuote {
      index: quote,
      reason: format!(
        "the quote implies a discount factor that is not finite and positive, got {discount_factor:?}"
      ),
    })
  }
}

/// `instrument`'s answer at `place`: a node, or for `Place::Miss` its floating leg less its fixed
/// leg at the quoted rate, per unit notional.
fn answer<T: RealExt>(
  place: Place<'_, T>,
  instrument: &BootstrapInstrument<T>,
  discount: Option<&DiscountCurve<T>>,
  method: InterpolationMethod,
  quote: usize,
) -> Result<T, QuantError> {
  match (instrument, discount) {
    (
      BootstrapInstrument::SwapWithSchedule {
        rate,
        start,
        fixed_times,
        fixed_accruals,
        float_times,
      },
      Some(discount),
    ) => dual_curve::swap_node(
      place,
      *rate,
      (fixed_times, fixed_accruals),
      (*start, float_times),
      discount,
      method,
      quote,
    ),
    _ => single_curve_node(place, instrument, method, quote),
  }
}

/// A quote's equation in the discount factor `x` at its maturity,
/// `D(start) − x = rate·(Σⱼ aⱼD(tⱼ) + accrual·x)`, on the coupons `(tⱼ, aⱼ)` paid before it.
struct Equation<T, C> {
  start: T,
  rate: T,
  accrual: T,
  coupons: C,
}

impl<T: RealExt, C: Iterator<Item = (T, T)> + Clone> Equation<T, C> {
  /// `D(start) − rate·Σⱼ aⱼD(tⱼ)`: linear in the reads, so their slopes in `x` give its own.
  fn value(&self, start: T, annuity: T) -> T {
    start - self.rate * annuity
  }

  fn slope(&self) -> T {
    T::one() + self.rate * self.accrual
  }
}

/// The equation each single-curve quote prices, solved for its pillar.
fn single_curve_node<T: RealExt>(
  place: Place<'_, T>,
  instrument: &BootstrapInstrument<T>,
  method: InterpolationMethod,
  quote: usize,
) -> Result<T, QuantError> {
  let maturity = instrument.maturity();
  let single = |start: T, rate: T, accrual: T| Equation {
    start,
    rate,
    accrual,
    coupons: std::iter::empty(),
  };
  match instrument {
    BootstrapInstrument::Deposit { rate, .. } => {
      let equation = single(T::zero(), *rate, maturity);
      node(place, maturity, method, quote, equation)
    }
    BootstrapInstrument::Fra { start, end, rate } => {
      let equation = single(*start, *rate, *end - *start);
      node(place, maturity, method, quote, equation)
    }
    BootstrapInstrument::Future {
      start,
      end,
      price,
      sigma,
    } => {
      let hundred = T::from_f64_fast(100.0);
      let futures_rate = (hundred - *price) / hundred;
      let convexity = futures_convexity(*sigma, *start, *end);
      let equation = single(*start, futures_rate - convexity, *end - *start);
      node(place, maturity, method, quote, equation)
    }
    BootstrapInstrument::Swap {
      rate, frequency, ..
    } => {
      let delta = T::one() / T::from_f64_fast(f64::from(frequency.periods_per_year()));
      let payments = validate::whole_payments(quote, maturity, *frequency)?;
      let equation = Equation {
        start: T::zero(),
        rate: *rate,
        accrual: delta,
        coupons: (1..payments).map(move |i| (T::from_f64_fast(i as f64) * delta, delta)),
      };
      node(place, maturity, method, quote, equation)
    }
    BootstrapInstrument::SwapWithSchedule {
      rate,
      start,
      fixed_times,
      fixed_accruals,
      ..
    } => {
      let last = fixed_times.len() - 1;
      let equation = Equation {
        start: *start,
        rate: *rate,
        accrual: fixed_accruals[last],
        coupons: (0..last).map(move |i| (fixed_times[i], fixed_accruals[i])),
      };
      node(place, maturity, method, quote, equation)
    }
  }
}

/// The node at `maturity` that solves `equation`: its direct formula where every read sits at or
/// before the last pillar (the origin before the first), else its root on the curve holding it.
fn node<T: RealExt, C: Iterator<Item = (T, T)> + Clone>(
  place: Place<'_, T>,
  maturity: T,
  method: InterpolationMethod,
  quote: usize,
  equation: Equation<T, C>,
) -> Result<T, QuantError> {
  let points = match place {
    Place::Next(points) => points,
    Place::At(curve, slot) => {
      let residual = on_whole_curve(curve, slot, method, equation);
      return trial_node(curve[slot].discount_factor, residual).ok_or_else(|| no_root(quote));
    }
    Place::Miss(curve, slot) => {
      let mut residual = on_whole_curve(curve, slot, method, equation);
      return Ok(residual(curve[slot].discount_factor).0);
    }
  };
  let origin = CurvePoint {
    time: T::zero(),
    discount_factor: T::one(),
  };
  let last = points.last().copied().unwrap_or(origin);
  let read = |t: T| interpolate_discount_factor(points, t, method);
  let past = |t: T| t > last.time;
  let start = read(equation.start);
  let (mut annuity, mut coupons, mut known) = (T::zero(), 0, (T::zero(), 0));
  for (t, accrual) in equation.coupons.clone() {
    annuity += accrual * read(t);
    coupons += 1;
    if !past(t) {
      known = (annuity, coupons);
    }
  }
  let direct = equation.value(start, annuity) / equation.slope();
  if !past(equation.start) && known.1 == coupons {
    return Ok(direct);
  }
  let node = CurvePoint {
    time: maturity,
    discount_factor: direct,
  };
  let mut reads = match Segment::new(&last, &node, method) {
    Some(segment) => Reads::Local {
      segment,
      start: (!past(equation.start)).then_some(start),
      known: known.0,
      skip: known.1,
    },
    None => Reads::Whole {
      trial: points.iter().copied().chain([node]).collect(),
      slot: points.len(),
      method,
    },
  };
  let guess = if direct.is_finite() && direct > T::zero() {
    direct
  } else {
    last.discount_factor
  };
  let residual = |x: T| {
    let (start, annuity, slopes) = reads.at(&equation, x);
    let slope = slopes.map(|(start, annuity)| equation.value(start, annuity) - equation.slope());
    (equation.value(start, annuity) - equation.slope() * x, slope)
  };
  trial_node(guess, residual).ok_or_else(|| no_root(quote))
}

/// `equation`'s value against the node in `slot` of the whole `curve`, every other pillar held.
fn on_whole_curve<T: RealExt, C: Iterator<Item = (T, T)> + Clone>(
  curve: &[CurvePoint<T>],
  slot: usize,
  method: InterpolationMethod,
  equation: Equation<T, C>,
) -> impl FnMut(T) -> (T, Option<T>) {
  let mut reads = Reads::Whole {
    trial: curve.to_vec(),
    slot,
    method,
  };
  move |x: T| {
    let (start, annuity, _) = reads.at(&equation, x);
    (equation.value(start, annuity) - equation.slope() * x, None)
  }
}

fn no_root(quote: usize) -> QuantError {
  QuantError::Optimizer {
    what: "bootstrap",
    reason: format!("no discount factor reprices quote {quote} on the curve that holds its node"),
  }
}

/// An equation's reads on the curve that holds its node.
enum Reads<T: RealExt> {
  /// A local method: the reads at or before the last pillar taken once, the rest on its segment.
  Local {
    segment: Segment<T>,
    start: Option<T>,
    known: T,
    skip: usize,
  },
  /// A method whose later pillar reshapes the earlier intervals: every read on the trial curve,
  /// its node at `slot`.
  Whole {
    trial: Vec<CurvePoint<T>>,
    slot: usize,
    method: InterpolationMethod,
  },
}

impl<T: RealExt> Reads<T> {
  /// `D(start)` and `Σⱼ aⱼD(tⱼ)` at node `x`, with their slopes in `x` where the method gives them.
  fn at<C: Iterator<Item = (T, T)> + Clone>(
    &mut self,
    equation: &Equation<T, C>,
    x: T,
  ) -> (T, T, Option<(T, T)>) {
    match self {
      Reads::Local {
        segment,
        start,
        known,
        skip,
      } => {
        let segment = segment.ending_at(x);
        let (start, start_slope) = match *start {
          Some(start) => (start, T::zero()),
          None => {
            let (d, elasticity) = segment.read(equation.start);
            (d, elasticity * d / x)
          }
        };
        let (mut annuity, mut weighted) = (*known, T::zero());
        for (t, accrual) in equation.coupons.clone().skip(*skip) {
          let (d, elasticity) = segment.read(t);
          annuity += accrual * d;
          weighted += accrual * elasticity * d;
        }
        (start, annuity, Some((start_slope, weighted / x)))
      }
      Reads::Whole {
        trial,
        slot,
        method,
      } => {
        trial[*slot].discount_factor = x;
        let (trial, method) = (&trial[..], *method);
        let read = |t: T| interpolate_discount_factor(trial, t, method);
        let start = read(equation.start);
        let annuity = equation
          .coupons
          .clone()
          .fold(T::zero(), |sum, (t, accrual)| sum + accrual * read(t));
        (start, annuity, None)
      }
    }
  }
}

/// Hull's convexity adjustment `σ²·t₁·t₂/2`, a futures rate less it being the forward's.
pub(crate) fn futures_convexity<T: RealExt>(sigma: T, start: T, end: T) -> T {
  T::from_f64_fast(0.5) * sigma * sigma * start * end
}

#[cfg(test)]
mod tests;
