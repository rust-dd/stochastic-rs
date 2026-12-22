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
  let quotes = ordered_quotes(spec, numbers)?;
  let points = if segment::is_local(spec.method) {
    first_pass(&quotes, spec.discount, spec.method)?
  } else {
    global_nodes(&quotes, spec.discount, spec.method)?
  };
  Ok(DiscountCurve::new(points, spec.method))
}

/// Validate in input order and carry each caller's quote number through every solve.
fn ordered_quotes<'a, T: RealExt>(
  spec: BootstrapSpec<'a, T>,
  numbers: Option<&[usize]>,
) -> Result<Vec<(&'a BootstrapInstrument<T>, usize)>, QuantError> {
  if spec.instruments.is_empty() {
    return Err(QuantError::InsufficientData {
      what: "instruments",
      needed: 1,
      got: 0,
    });
  }
  let mut quotes = Vec::with_capacity(spec.instruments.len());
  for (index, instrument) in spec.instruments.iter().enumerate() {
    let quote = numbers.map_or(index, |numbers| numbers[index]);
    validate::check(quote, instrument, spec.discount.is_some())?;
    quotes.push((instrument, quote));
  }
  quotes.sort_by(|(a, _), (b, _)| a.maturity().nan_last(&b.maturity()));
  for pair in quotes.windows(2) {
    let (a, first) = pair[0];
    let (b, second) = pair[1];
    if a.maturity() == b.maturity() {
      return Err(QuantError::InvalidQuote {
        index: second,
        reason: format!(
          "maturity must differ from quote {first}'s, got maturity = {:?} for both",
          b.maturity()
        ),
      });
    }
  }
  Ok(quotes)
}

/// Solve each pillar using only earlier maturities. This completes a local bootstrap.
fn first_pass<T: RealExt>(
  quotes: &[(&BootstrapInstrument<T>, usize)],
  discount: Option<&DiscountCurve<T>>,
  method: InterpolationMethod,
) -> Result<Vec<CurvePoint<T>>, QuantError> {
  let mut points = Vec::with_capacity(quotes.len());
  for &(instrument, quote) in quotes {
    let discount_factor = quote_node(Place::Next(&points), instrument, discount, method, quote)?;
    points.push(CurvePoint {
      time: instrument.maturity(),
      discount_factor,
    });
  }
  Ok(points)
}

/// Later pillars can reshape earlier intervals, even when a partial curve has no next node.
fn global_nodes<T: RealExt>(
  quotes: &[(&BootstrapInstrument<T>, usize)],
  discount: Option<&DiscountCurve<T>>,
  method: InterpolationMethod,
) -> Result<Vec<CurvePoint<T>>, QuantError> {
  let tolerance = T::from_f64_fast(1024.0) * T::machine_epsilon();
  let solve = |points: &mut [CurvePoint<T>]| {
    newton::reprice_together(points, quotes, discount, method, tolerance)
  };
  let (mut first, original) = match first_pass(quotes, discount, method) {
    Ok(start) => {
      let mut points = start.clone();
      if sweep::settles(&mut points, quotes, discount, method, tolerance) {
        return Ok(points);
      }
      points.copy_from_slice(&start);
      let Err(error) = solve(&mut points) else {
        return Ok(points);
      };
      (Some(start), error)
    }
    Err(error) => (None, error),
  };
  if method != InterpolationMethod::MonotoneConvex {
    return Err(original);
  }

  // Only the starting discounts are log-linear. Every Newton step uses the requested method.
  let Ok(mut points) = first_pass(
    quotes,
    discount,
    InterpolationMethod::LogLinearOnDiscountFactors,
  ) else {
    return Err(original);
  };
  // The two starts can straddle a region where Newton converges. Save their midpoint
  // before the second solve moves the nodes, if the original first pass completed.
  if let Some(start) = &mut first {
    for (a, b) in start.iter_mut().zip(&points) {
      a.discount_factor += (b.discount_factor - a.discount_factor) * T::from_f64_fast(0.5);
    }
  }
  if let Err(error) = solve(&mut points) {
    let Some(mut middle) = first else {
      return Err(original);
    };
    solve(&mut middle).map_err(|_| error)?;
    return Ok(middle);
  }
  Ok(points)
}

/// What a quote answers on a curve: its node past the pillars built so far, its node in its slot
/// of the whole curve with every other pillar held, or its miss on the whole curve as it stands.
#[derive(Clone, Copy)]
pub(in crate::curves) enum Place<'a, T: RealExt> {
  Next(&'a [CurvePoint<T>]),
  At(&'a [CurvePoint<T>], usize),
  Miss(&'a [CurvePoint<T>], usize),
}

/// Reprice the finished curve in maturity order. Sweeps can stop at the first
/// miss, while Newton needs the full vector in precisely the same units.
fn residuals<'a, T: RealExt>(
  points: &'a [CurvePoint<T>],
  quotes: &'a [(&'a BootstrapInstrument<T>, usize)],
  discount: Option<&'a DiscountCurve<T>>,
  method: InterpolationMethod,
) -> impl Iterator<Item = Result<T, QuantError>> + 'a {
  quotes
    .iter()
    .enumerate()
    .map(move |(slot, &(instrument, quote))| {
      answer(
        Place::Miss(points, slot),
        instrument,
        discount,
        method,
        quote,
      )
    })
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

  /// Read the start and the pre-maturity annuity without cloning the curve.
  fn read(&self, points: &[CurvePoint<T>], method: InterpolationMethod) -> (T, T) {
    let read = |t: T| interpolate_discount_factor(points, t, method);
    let start = read(self.start);
    let annuity = self
      .coupons
      .clone()
      .fold(T::zero(), |sum, (t, accrual)| sum + accrual * read(t));
    (start, annuity)
  }

  fn residual(&self, points: &[CurvePoint<T>], slot: usize, method: InterpolationMethod) -> T {
    let (start, annuity) = self.read(points, method);
    self.value(start, annuity) - self.slope() * points[slot].discount_factor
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
      let mut trial = curve.to_vec();
      let residual = |x| {
        trial[slot].discount_factor = x;
        (equation.residual(&trial, slot, method), None)
      };
      return trial_node(curve[slot].discount_factor, residual).ok_or_else(|| no_root(quote));
    }
    Place::Miss(curve, slot) => return Ok(equation.residual(curve, slot, method)),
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
        let (start, annuity) = equation.read(trial, *method);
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
