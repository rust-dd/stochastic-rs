//! Newton on every node at once, for a ladder whose Gauss–Seidel sweeps do not contract: steps in
//! the nodes' logarithms, each halved until the misses' norm falls.
//!
//! Reference: Moré et al. (1980), MINPACK-1 `fdjac1`, ANL-80-74, DOI 10.2172/6997568
//! Reference: Kelley (2023), arXiv:2307.16051, eq. (1.6)
//! Reference: Armijo (1966), Pac. J. Math. 16(1), 1–3, Cor. 2's halving, DOI 10.2140/pjm.1966.16.1

use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_distributions::linalg;

use super::Place;
use super::answer;
use crate::QuantError;
use crate::curves::discount_curve::DiscountCurve;
use crate::curves::types::BootstrapInstrument;
use crate::curves::types::CurvePoint;
use crate::curves::types::InterpolationMethod;
use crate::traits::RealExt;

/// Bounds each run's work; a forward-difference run that reaches it hands over to a central one.
const MAX_STEPS: usize = 50;

/// Newton off a forward-difference Jacobian, and from where those steps stop short of the quotes
/// off a central one: at monotone convex's kinks a one-sided difference reads one side only.
pub(super) fn reprice_together<T: RealExt>(
  points: &mut [CurvePoint<T>],
  quotes: &[(&BootstrapInstrument<T>, usize)],
  discount: Option<&DiscountCurve<T>>,
  method: InterpolationMethod,
  tolerance: T,
) -> Result<(), QuantError> {
  let tolerance = tolerance.to_f64().unwrap_or(f64::NAN);
  let misses = |curve: &[CurvePoint<T>]| {
    quotes
      .iter()
      .enumerate()
      .map(|(slot, &(instrument, quote))| {
        let miss = answer(
          Place::Miss(curve, slot),
          instrument,
          discount,
          method,
          quote,
        )?;
        Ok(miss.to_f64().unwrap_or(f64::NAN))
      })
      .collect::<Result<Array1<f64>, QuantError>>()
  };
  let mut miss = misses(points)?;
  for central in [false, true] {
    if steps(points, &mut miss, misses, central, tolerance)? {
      return Ok(());
    }
  }
  let (quote, worst) = quotes
    .iter()
    .zip(&miss)
    .map(|(&(_, quote), miss)| (quote, miss.abs()))
    .max_by(|a, b| a.1.nan_last(&b.1))
    .unwrap_or((0, 0.0));
  Err(QuantError::Optimizer {
    what: "bootstrap",
    reason: format!(
      "Newton on every node found no curve that reprices the quotes together: quote {quote} is left {worst:?} of a unit notional off"
    ),
  })
}

/// A small step can still miss a quote at a kink. Each exit checks the actual repricing error.
fn steps<T: RealExt>(
  points: &mut [CurvePoint<T>],
  miss: &mut Array1<f64>,
  misses: impl Fn(&[CurvePoint<T>]) -> Result<Array1<f64>, QuantError> + Copy,
  central: bool,
  tolerance: f64,
) -> Result<bool, QuantError> {
  let repriced = |errors: &Array1<f64>| errors.iter().all(|v| v.abs() <= tolerance);
  for _ in 0..MAX_STEPS {
    let Some(step) = newton_step(points, miss, misses, central)? else {
      break;
    };
    let size = f64::max_or_nan_fold(step.iter().map(|log| log.abs()));
    if size <= tolerance {
      let last = moved(points, &step, 1.0);
      let residual = misses(&last)?;
      if repriced(&residual) {
        points.copy_from_slice(&last);
        *miss = residual;
      }
      break;
    }
    let norm = miss.dot(miss);
    let (mut share, mut lower) = (1.0, None);
    while lower.is_none() && share * size > tolerance {
      let trial = moved(points, &step, share);
      let trial_miss = misses(&trial)?;
      if trial_miss.dot(&trial_miss) < norm {
        lower = Some((trial, trial_miss));
      }
      share *= 0.5;
    }
    let Some((trial, trial_miss)) = lower else {
      break;
    };
    points.copy_from_slice(&trial);
    *miss = trial_miss;
  }
  Ok(repriced(miss))
}

/// The Newton step in the nodes' logarithms, each node bumped by `√ε` of itself, up or up and
/// down; `None` where that Jacobian is singular or not finite.
fn newton_step<T: RealExt>(
  points: &[CurvePoint<T>],
  miss: &Array1<f64>,
  misses: impl Fn(&[CurvePoint<T>]) -> Result<Array1<f64>, QuantError>,
  central: bool,
) -> Result<Option<Array1<f64>>, QuantError> {
  let bump = T::machine_epsilon().sqrt();
  let width = bump.to_f64().unwrap_or(f64::NAN);
  let mut jacobian = Array2::<f64>::zeros((points.len(), points.len()));
  let mut bumped = points.to_vec();
  for slot in 0..points.len() {
    bumped[slot].discount_factor = points[slot].discount_factor * (T::one() + bump);
    let up = misses(&bumped)?;
    let column = if central {
      bumped[slot].discount_factor = points[slot].discount_factor * (T::one() - bump);
      (up - misses(&bumped)?) / (2.0 * width)
    } else {
      (up - miss) / width
    };
    jacobian.column_mut(slot).assign(&column);
    bumped[slot] = points[slot];
  }
  Ok(linalg::solve(jacobian.view(), (-miss).view()))
}

/// `points` with each node `share` of `step` along, a step in the nodes' logarithms.
fn moved<T: RealExt>(
  points: &[CurvePoint<T>],
  step: &Array1<f64>,
  share: f64,
) -> Vec<CurvePoint<T>> {
  points
    .iter()
    .zip(step)
    .map(|(point, log)| CurvePoint {
      time: point.time,
      discount_factor: point.discount_factor * T::from_f64_fast(share * log).exp(),
    })
    .collect()
}

#[cfg(test)]
mod tests;
