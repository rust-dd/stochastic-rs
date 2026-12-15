use basin::CostFunction;
use basin::Gradient;
use basin::LineSearch;
use basin::LineSearchBounds;
use basin::LineSearchContext;
use basin::LineSearchResult;

use crate::optim::more_thuente;

/// An objective that reports whether a line search met a point where it has no value.
pub(super) trait Walled {
  /// Starts (`true`) or ends watching; while watching, every evaluation after such a point may
  /// return the penalty unevaluated.
  fn watch(&self, on: bool);

  fn walled(&self) -> bool;
}

/// Moré–Thuente that steps back: a search that met a point without a value runs again under a
/// step cap, halved until none is met, so no interpolation reads the penalty.
/// Reference: basin's `HagerZhang`, whose non-finite trials "cause the search to contract".
pub(super) struct SteppingBack<'a, P>(pub(super) &'a P);

impl<P> LineSearch<&P, Vec<f64>, f64> for SteppingBack<'_, P>
where
  P: CostFunction<Param = Vec<f64>, Output = f64> + Gradient<Gradient = Vec<f64>> + Walled,
{
  type Error = P::Error;

  fn search(
    &mut self,
    context: &mut LineSearchContext<'_, &P, Vec<f64>>,
  ) -> Result<LineSearchResult<Vec<f64>>, Self::Error> {
    let Some(bounds) = context.bounds() else {
      return more_thuente().search(context);
    };
    // A trial below the least step, the first one `1/‖d‖` on a steep start or the step to a bound,
    // would be lifted `√ε ‖d‖` away or refused. Scale the least step with that trial.
    let trial = bounds.initial();
    let search = more_thuente();
    let least = search.stpmin * if trial < search.stpmin { trial } else { 1.0 };
    let mut search = search.stpmin(least);
    let cost = context.cost();
    let mut run = |bounds| {
      self.0.watch(true);
      let result = context.with_restricted_bounds(bounds, |ctx| search.search(ctx));
      let walled = self.0.walled();
      self.0.watch(false);
      result.map(|result| (!walled).then_some(result))
    };
    if let Some(result) = run(bounds)? {
      return Ok(result);
    }
    // Moré–Thuente takes no step below its least one, which ends the halving.
    let mut cap = trial;
    while cap > 0.0 && cap >= least {
      if let Some(result) = run(LineSearchBounds::new(cap, cap))? {
        // A capped step without a gain would trip the solver's cost tolerance at the wall.
        if let LineSearchResult::Accepted { cost: next, .. } = &result
          && cost - next > f64::EPSILON
        {
          return Ok(result);
        }
        break;
      }
      cap *= 0.5;
    }
    Ok(LineSearchResult::Failed)
  }
}

#[cfg(test)]
mod tests {
  use std::cell::Cell;
  use std::convert::Infallible;

  use basin::Problem;

  use super::*;

  /// `(x − 3)²` up to `x = 1` and the penalty past it; `seen` holds each value handed out.
  struct Cliff {
    watching: Cell<bool>,
    met: Cell<bool>,
    seen: std::cell::RefCell<Vec<f64>>,
  }

  const PENALTY: f64 = 1e100;

  impl Cliff {
    fn value(&self, x: f64) -> f64 {
      let value = if x > 1.0 || self.met.get() {
        self.met.set(self.watching.get());
        PENALTY
      } else {
        (x - 3.0).powi(2)
      };
      self.seen.borrow_mut().push(value);
      value
    }
  }

  impl Walled for Cliff {
    fn watch(&self, on: bool) {
      self.watching.set(on);
      self.met.set(false);
    }

    fn walled(&self) -> bool {
      self.met.get()
    }
  }

  impl CostFunction for Cliff {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
      Ok(self.value(x[0]))
    }
  }

  impl Gradient for Cliff {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
      Ok(vec![
        (self.value(x[0] + 1e-6) - self.value(x[0] - 1e-6)) / 2e-6,
      ])
    }
  }

  fn cliff() -> Cliff {
    Cliff {
      watching: Cell::new(false),
      met: Cell::new(false),
      seen: std::cell::RefCell::new(Vec::new()),
    }
  }

  /// From 0 along `+6` the unit step lands at 6, past the cliff at 1: the search halves its cap to
  /// `1/8`, where every probe has a value, and returns a step whose point and slope have one.
  #[test]
  fn a_search_past_a_point_without_a_value_steps_back_to_one_with_it() {
    let objective = cliff();
    let mut problem = Problem::new(&objective);
    let bounds = LineSearchBounds::new(1.0, 10.0);
    let (at, slope, along) = (vec![0.0], vec![-6.0], vec![6.0]);
    let mut context =
      LineSearchContext::new(&mut problem, &at, 9.0, &slope, &along).with_bounds(bounds);
    let result = SteppingBack(&objective).search(&mut context).unwrap();
    let LineSearchResult::Accepted {
      step,
      param,
      cost,
      gradient: Some(gradient),
    } = result
    else {
      panic!("expected an evaluated step");
    };
    assert_eq!(step, 0.125);
    assert_eq!(param, vec![0.75]);
    assert!((cost - 5.0625).abs() < 1e-12 && gradient[0] < 0.0);
    // The accepted run starts after the last penalty: nothing in it was read from the constant.
    let seen = objective.seen.borrow();
    assert_eq!(context.bounds(), Some(bounds));
    let counts = context.counts();
    assert_eq!(
      seen.len() as u64,
      counts.cost_evals + 2 * counts.gradient_evals
    );
    let last_penalty = seen.iter().rposition(|&v| v == PENALTY).unwrap();
    assert_eq!(seen.len() - last_penalty - 1, 3, "{seen:?}");
  }

  /// The plain search reads the penalty into its interpolation: its step is `1.5e-4` for `1/8`.
  #[test]
  fn the_plain_search_interpolates_through_the_penalty() {
    let objective = cliff();
    let mut problem = Problem::new(&objective);
    let bounds = LineSearchBounds::new(1.0, 10.0);
    let (at, slope, along) = (vec![0.0], vec![-6.0], vec![6.0]);
    let mut context =
      LineSearchContext::new(&mut problem, &at, 9.0, &slope, &along).with_bounds(bounds);
    let step = more_thuente()
      .search(&mut context)
      .unwrap()
      .step()
      .expect("a step");
    assert!(step < 1e-3, "step {step}");
  }

  /// `10²⁰ x²/2` from 1, whose first trial `1/‖d‖ = 10⁻²⁰` lands on the minimum.
  struct Steep;

  impl Walled for Steep {
    fn watch(&self, _on: bool) {}

    fn walled(&self) -> bool {
      false
    }
  }

  impl CostFunction for Steep {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
      Ok(0.5e20 * x[0] * x[0])
    }
  }

  impl Gradient for Steep {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
      Ok(vec![1e20 * x[0]])
    }
  }

  /// A first trial below Moré–Thuente's least step `√ε` is searched from the trial: lifted to
  /// `√ε` it is a step `√ε ‖d‖ = 1.5e12` long, which the plain search returns, uphill.
  #[test]
  fn a_first_trial_below_the_least_step_is_not_lifted_to_it() {
    let bounds = LineSearchBounds::new(1e-20, 1e10);
    let (at, slope, along) = (vec![1.0], vec![1e20], vec![-1e20]);
    let mut problem = Problem::new(&Steep);
    let mut context =
      LineSearchContext::new(&mut problem, &at, 0.5e20, &slope, &along).with_bounds(bounds);
    let result = SteppingBack(&Steep).search(&mut context).unwrap();
    assert_eq!(result.step(), Some(1e-20));
    assert!(matches!(
      result,
      LineSearchResult::Accepted { cost: 0.0, .. }
    ));
    let plain = more_thuente().search(&mut context).unwrap();
    assert_eq!(plain.step(), Some(f64::EPSILON.sqrt()));
    assert!(matches!(plain, LineSearchResult::Accepted { cost, .. } if cost > 0.5e20));
  }

  /// `x` from 1 along `−10¹²` with a bound at `1 − 0.1`: the step to it, `10⁻¹³`, is below the
  /// least step, where the plain search refuses to start.
  #[test]
  fn a_step_to_a_bound_below_the_least_step_is_taken() {
    struct Slope;
    impl Walled for Slope {
      fn watch(&self, _on: bool) {}

      fn walled(&self) -> bool {
        false
      }
    }

    impl CostFunction for Slope {
      type Param = Vec<f64>;
      type Output = f64;
      type Error = Infallible;

      fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(x[0])
      }
    }

    impl Gradient for Slope {
      type Gradient = Vec<f64>;

      fn gradient(&self, _x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(vec![1.0])
      }
    }
    let bounds = LineSearchBounds::new(1e-13, 1e-13);
    let (at, slope, along) = (vec![1.0], vec![1.0], vec![-1e12]);
    let mut problem = Problem::new(&Slope);
    let mut context =
      LineSearchContext::new(&mut problem, &at, 1.0, &slope, &along).with_bounds(bounds);
    let result = SteppingBack(&Slope).search(&mut context).unwrap();
    assert_eq!(result.step(), Some(1e-13));
    assert!(matches!(result, LineSearchResult::Accepted { param, .. } if param == [0.9]));
    let plain = more_thuente().search(&mut context).unwrap();
    assert_eq!(plain, LineSearchResult::Failed);
  }

  /// With no value anywhere along the direction there is no step, and the solver ends unconverged.
  #[test]
  fn a_direction_without_any_value_is_a_failed_search() {
    let objective = cliff();
    let mut problem = Problem::new(&objective);
    let bounds = LineSearchBounds::new(1.0, 10.0);
    let (at, slope, along) = (vec![1.0], vec![-4.0], vec![4.0]);
    let mut context =
      LineSearchContext::new(&mut problem, &at, 4.0, &slope, &along).with_bounds(bounds);
    let result = SteppingBack(&objective).search(&mut context).unwrap();
    assert_eq!(result, LineSearchResult::Failed);
  }
}
