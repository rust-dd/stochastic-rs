//! Candidate selection and likelihood searches for the variance-gamma fit.
//! Reference: Madan et al. (1998), Eur. Fin. Rev. 2(1), 79-105, DOI 10.1023/A:1009703431535

use super::ORDER;
use super::Sample;
use super::coordinates;
use super::law;
use super::point;
use super::refits::refit_round;
use super::seat;
use crate::optim::certificate::Axis;
use crate::optim::certificate::Stop;
use crate::optim::certificate::bar;
use crate::optim::certificate::beside;
use crate::optim::certificate::first_step;
use crate::optim::certificate::rests;
use crate::optim::search::Coordinate;
use crate::optim::search::Found;
use crate::optim::search::NO_VALUE;
use crate::optim::search::approach;
use crate::optim::search::by_differences;
use crate::optim::search::descend;
use crate::optim::search::minimise;

/// Searches after the first stage at most, then as many rounds of refits a pass, each with a fifth
/// read only to word a fit with a move left: a bound its last search named, or `not stationary`.
const ROUNDS: usize = 4;

/// Observations a scan for `μ` reads on each side of the best one with the law held, and at most
/// as many evenly through the sample first: up to 1,282 likelihoods where neither climb moves.
const REACH: usize = 256;

/// Seats either side of the lowest whose law a round of refits reads, four times as many in all
/// at most; the seats four and sixteen times as far from the first are read besides.
const REFITS: usize = 16;

/// Dips of the held reading within `REACH` places that the last pass refits from a converged point:
/// where observations crowd a seat both readings dip, past rises the climb does not cross.
const SCREENED: usize = 4;

/// `ν` from which the density is not twice differentiable at `μ`, its power `2/ν − 1` there at
/// most two: the likelihood's curvature in `μ` has no bound at an observation.
const ROUGH: f64 = 2.0 / 3.0;

/// The logarithm of the location's distance past the sample's end, in deviations, within
/// `ln(1/ε)` of zero: below, `μ` is that end to the spacing of the doubles.
const DISTANCE: f64 = 36.0;

/// What a search holds the law's location by: the law's mean, a double, or the logarithm of its
/// distance past the sample's end, where a step of `μ` in deviations crosses the edge of the law.
#[derive(Clone, Copy, PartialEq)]
enum Location {
  Mean,
  Seated,
  Beyond,
}

struct Search<'a, C> {
  sample: &'a Sample,
  cusps: &'a [f64],
  cost: C,
  floats: bool,
  chart: [Coordinate; 4],
  held: [Coordinate; 3],
  past: [Coordinate; 4],
}

struct Progress {
  natural: [f64; 4],
  iterations: usize,
  capped: bool,
  stop: Option<Stop>,
  last: Option<Location>,
  cold: Vec<Vec<f64>>,
  read: Vec<Option<(f64, [f64; 3])>>,
}

enum Candidate {
  Mean,
  Beyond,
  Seated {
    at: f64,
    from: [f64; 3],
    free_scale: Option<f64>,
  },
}

pub(super) fn optimise(
  sample: &Sample,
  cusps: &[f64],
  cost: impl Fn([f64; 4]) -> f64,
) -> ([f64; 4], Stop, usize, bool) {
  let search = Search::new(sample, cusps, cost);
  let mut progress = search.initial();
  for (refits, screened) in [(false, 0), (true, 0), (true, SCREENED)] {
    if screened > 0 && !progress.stop.as_ref().is_some_and(Stop::converged) {
      break;
    }
    for round in 0..=ROUNDS {
      let began = !refits || round > 0;
      let Some(candidate) = search.candidate(&mut progress, refits, began, screened) else {
        break;
      };
      // The final read tests for a remaining move without replacing a known bound.
      if round == ROUNDS {
        if !matches!(progress.stop, Some(Stop::Bound(_))) {
          progress.stop = Some(Stop::NotStationary);
        }
        break;
      }
      let (natural, found, location) = search.refine(progress.natural, candidate);
      progress.natural = natural;
      progress.iterations += found.iterations;
      progress.stop = Some(found.stop);
      progress.last = Some(location);
    }
  }
  let stop = progress.stop.expect("a search follows the first stage");
  (progress.natural, stop, progress.iterations, progress.capped)
}

impl<'a, C: Fn([f64; 4]) -> f64> Search<'a, C> {
  fn new(sample: &'a Sample, cusps: &'a [f64], cost: C) -> Self {
    let sd = sample.sd;
    let [s, a, r] = coordinates(sd);
    let chart = [s, a, r, Coordinate::location(0.0, 1.0)];
    let [s, a, r] = coordinates(sd);
    Self {
      sample,
      cusps,
      cost,
      floats: sample.mean + first_step(sd) != sample.mean,
      chart,
      held: coordinates(sd),
      past: [s, a, r, Coordinate::log_within(-DISTANCE, DISTANCE)],
    }
  }

  // The fourth coordinate is the law's mean μ + θ in sample deviations from the sample mean.
  fn placed(&self, p: &[f64]) -> [f64; 4] {
    let [sigma, nu, theta] = law(p);
    [
      sigma,
      nu,
      theta,
      self.sample.mean + self.sample.sd * p[3] - theta,
    ]
  }

  fn initial(&self) -> Progress {
    let (x, mean, sd) = (&self.sample.x, self.sample.mean, self.sample.sd);
    let n = x.len();
    let joint = |p: &[f64]| (self.cost)(self.placed(p));
    let mut centre = Vec::new();
    for nu0 in [0.3_f64, 1.0] {
      for share0 in [-0.2_f64, 0.0, 0.2] {
        let order = (1.0 / nu0 - 0.5).ln();
        centre.push(vec![sd.ln(), order, 2.0 * share0.atanh(), 0.0]);
      }
    }
    // Starts beside the gamma law of the sample's skewness, 2√ν.
    let skew = x.iter().map(|v| ((v - mean) / sd).powi(3)).sum::<f64>() / n as f64;
    let order = (4.0 / (skew * skew) - 0.5).max(1.0).ln().min(0.5 * ORDER.1);
    let face = [0.9_f64, 0.99, 0.999]
      .map(|share| vec![sd.ln(), order, 2.0 * share.atanh().copysign(skew), 0.0]);
    let (mut stage, iterations, mut capped) = descend(joint, by_differences, &centre, &self.chart);
    let (other, steps, cap) = descend(joint, by_differences, &face, &self.chart);
    let low = joint(&stage);
    if joint(&other) < low - bar(low, n) {
      (stage, capped) = (other, cap);
    }
    let cold = centre
      .iter()
      .chain(&face)
      .map(|start| start[..3].to_vec())
      .collect();
    Progress {
      natural: self.placed(&stage),
      iterations: iterations + steps,
      capped,
      stop: None,
      last: None,
      cold,
      read: vec![None; self.cusps.len()],
    }
  }

  fn location(&self, nu: f64, mu: f64, last: Option<Location>) -> Location {
    if self.floats && (nu < ROUGH || (nu < 1.0 && last.is_none())) {
      Location::Mean
    } else if self.floats
      && nu < 1.0
      && (mu < self.cusps[0] || mu > self.cusps[self.cusps.len() - 1])
    {
      Location::Beyond
    } else {
      Location::Seated
    }
  }

  fn candidate(
    &self,
    progress: &mut Progress,
    refits: bool,
    began: bool,
    screened: usize,
  ) -> Option<Candidate> {
    let [sigma, nu, theta, mu] = progress.natural;
    let (n, sd) = (self.sample.x.len(), self.sample.sd);
    let here = (self.cost)(progress.natural);
    let location = self.location(nu, mu, progress.last);
    let seated = progress.last == Some(Location::Seated);
    let searched = progress.last == Some(location);
    let refitted = refits && searched && location != Location::Mean && nu >= ROUGH;
    // Refits can start only from a point they read. A repeated smooth search has its verdict.
    if !refitted && ((searched && !seated) || !began) {
      return None;
    }
    let cusps = self.cusps;
    let near = cusps.partition_point(|v| *v < mu);
    let below = near.saturating_sub(1);
    let nearer = near == cusps.len() || mu - cusps[below] <= cusps[near] - mu;
    let nearest = if nearer { below } else { near };
    let (lower, upper) = (nearest.saturating_sub(1), nearest + 1);
    let spacing = 0.5 * (cusps[upper.min(cusps.len() - 1)] - cusps[lower]) / sd;
    // Hold the law's mean fixed by moving the drift in the opposite direction to μ.
    let moved = |to: f64| [sigma, nu, theta + (mu - to), to];
    let stepped = || {
      let along = |u: &[f64]| Some((self.cost)(moved(mu + sd * u[0]))).filter(|c| *c < NO_VALUE);
      let axis = [Axis {
        low: f64::NEG_INFINITY,
        high: f64::INFINITY,
        scale: if refitted { spacing } else { 1.0 },
      }];
      let read = beside(along, &[0.0], &axis, n);
      (read.gain > read.bar()).then(|| mu + sd * read.best[0])
    };
    if refitted {
      let (low, at, from) = self.lowest_refit(progress, nearest, here, screened);
      if low < here - bar(here, n) {
        return Some(Candidate::Seated {
          at,
          from,
          free_scale: None,
        });
      }
      if location != Location::Seated {
        return None;
      }
    } else if location == Location::Mean {
      return Some(Candidate::Mean);
    } else if location == Location::Beyond {
      return Some(Candidate::Beyond);
    }
    let at = if refitted {
      stepped()?
    } else {
      let slack = match (seated, nu < 1.0) {
        (true, _) => -bar(here, n),
        (false, true) => 0.0,
        (false, false) => bar(here, n),
      };
      let peak = || {
        let (low, at) = seat(cusps, near, REACH, |v| (self.cost)(moved(v)));
        (low < here + slack).then_some(at)
      };
      match (nu >= ROUGH).then(peak).flatten() {
        Some(to) => to,
        None if !seated => mu,
        None => stepped()?,
      }
    };
    let [sigma, nu, drift, _] = moved(at);
    let free_scale = (refitted && self.floats && nu < 1.0).then_some(spacing);
    Some(Candidate::Seated {
      at,
      from: [sigma, nu, drift],
      free_scale,
    })
  }

  fn lowest_refit(
    &self,
    progress: &mut Progress,
    nearest: usize,
    here: f64,
    screened: usize,
  ) -> (f64, f64, [f64; 3]) {
    let [sigma, nu, theta, mu] = progress.natural;
    let cusps = self.cusps;
    let cost = &self.cost;
    let mut steps = 0;
    let fit = |place: usize, from: Option<(usize, &[f64; 3])>| {
      let [sigma, nu, theta, mu] = from.map_or(progress.natural, |(inner, law)| {
        [law[0], law[1], law[2], cusps[inner]]
      });
      let to = cusps[place];
      let profile = |q: &[f64]| {
        let [sigma, nu, theta] = law(q);
        cost([sigma, nu, theta, to])
      };
      // A neighbouring fit may have no finite likelihood at this observation.
      let warm = point([sigma, nu, theta + (mu - to)]);
      let starts = if profile(&warm) < NO_VALUE {
        std::slice::from_ref(&warm)
      } else {
        &progress.cold
      };
      let (at, taken, _) = approach(profile, by_differences, starts, &self.held);
      steps += taken;
      let [sigma, nu, theta] = law(&at);
      (cost([sigma, nu, theta, to]), [sigma, nu, theta])
    };
    if cusps[nearest] == mu {
      progress.read[nearest] = Some((here, [sigma, nu, theta]));
    }
    let dips = if progress.stop.as_ref().is_some_and(Stop::converged) {
      screened
    } else {
      0
    };
    let bound = (REFITS, 4 * REFITS, REACH, dips);
    let reading = |place: usize| {
      let to = cusps[place];
      let drift = theta + (mu - to);
      (cost([sigma, nu, drift, to]), [sigma, nu, drift])
    };
    let place = refit_round(&mut progress.read, nearest, bound, reading, fit);
    progress.iterations += steps;
    let (low, fitted) = progress.read[place].expect("a seat read");
    (low, cusps[place], fitted)
  }

  fn refine(&self, natural: [f64; 4], candidate: Candidate) -> ([f64; 4], Found, Location) {
    let [sigma, nu, theta, mu] = natural;
    let (n, mean, sd) = (self.sample.x.len(), self.sample.mean, self.sample.sd);
    let joint = |p: &[f64]| (self.cost)(self.placed(p));
    match candidate {
      Candidate::Mean => {
        let mut start = point([sigma, nu, theta]);
        start.push((mu + theta - mean) / sd);
        let found = minimise(joint, by_differences, &[&[start]], &[], &self.chart, &[], n);
        (self.placed(&found.at), found, Location::Mean)
      }
      Candidate::Beyond => {
        let (end, side) = if mu < self.cusps[0] {
          (self.cusps[0], -1.0)
        } else {
          (self.cusps[self.cusps.len() - 1], 1.0)
        };
        let outside = |q: &[f64]| {
          let [sigma, nu, theta] = law(q);
          (self.cost)([sigma, nu, theta, end + side * sd * q[3].exp()])
        };
        let mut start = point([sigma, nu, theta]);
        start.push(((mu - end).abs() / sd).ln().clamp(-DISTANCE, DISTANCE));
        let found = minimise(
          outside,
          by_differences,
          &[&[start]],
          &[],
          &self.past,
          &[],
          n,
        );
        let [sigma, nu, theta] = law(&found.at);
        // Within a first step of the distance's low end the location is the end itself.
        let to = if rests(found.at[3] + DISTANCE, 0.0, 1.0) {
          end
        } else {
          end + side * sd * found.at[3].exp()
        };
        ([sigma, nu, theta, to], found, Location::Beyond)
      }
      Candidate::Seated {
        at,
        from,
        free_scale: Some(spacing),
      } => {
        let mut start = point(from);
        start.push((at + from[2] - mean) / sd);
        let [s, a, r] = coordinates(sd);
        let freed = [s, a, r, Coordinate::location(start[3], spacing)];
        let found = minimise(joint, by_differences, &[&[start]], &[], &freed, &[], n);
        (self.placed(&found.at), found, Location::Seated)
      }
      Candidate::Seated {
        at,
        from,
        free_scale: None,
      } => {
        let profile = |q: &[f64]| {
          let [sigma, nu, theta] = law(q);
          (self.cost)([sigma, nu, theta, at])
        };
        let found = minimise(
          profile,
          by_differences,
          &[&[point(from)]],
          &[],
          &self.held,
          &[],
          n,
        );
        let [sigma, nu, theta] = law(&found.at);
        ([sigma, nu, theta, at], found, Location::Seated)
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::distfit::sample;

  #[test]
  fn locating_a_cusp_moves_the_drift_to_preserve_the_mean() {
    let sample = sample(ndarray::array![-1.0, 0.0, 1.0].view(), 3).unwrap();
    let search = Search::new(&sample, &sample.x, |p| (p[3] - 1.0).powi(2));
    let mut progress = Progress {
      natural: [0.25, 1.2, 0.5, 0.0],
      iterations: 0,
      capped: false,
      stop: None,
      last: None,
      cold: Vec::new(),
      read: vec![None; 3],
    };
    let Some(Candidate::Seated {
      at,
      from,
      free_scale,
    }) = search.candidate(&mut progress, false, true, 0)
    else {
      panic!("expected a fixed location at the minimum");
    };
    assert_eq!(at, 1.0);
    assert_eq!(from, [0.25, 1.2, -0.5]);
    assert_eq!(free_scale, None);
    assert_eq!(progress.iterations, 0);
  }
}
