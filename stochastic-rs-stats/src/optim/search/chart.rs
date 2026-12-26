//! What a family declares of its search: each coordinate's size, box and limits, and the
//! parameters that are zero at those limits.

use super::super::certificate::Axis;
use super::super::certificate::rests;

/// `e`-folds the logarithm of a scale may run from its centre: past `ln(1/ε)` the scale is under
/// the spacing of the doubles at the data's size.
pub(super) const FOLDS: f64 = 36.0;

/// `e`-folds the logarithm of a shape may run: past `ln(1/√ε)` a law is its limit to the rounding
/// of a likelihood, as Student's is the normal's.
pub(super) const SHAPE_FOLDS: f64 = 18.0;

/// What a fit as good at a limit says of the parameter it names.
#[derive(Clone, Copy)]
enum Word {
  Unidentified,
  Bound,
}

/// The parameter that is zero at an end of a coordinate, by how far `d` the coordinate is from
/// the middle of its box toward the other end: a logarithm's `e^d`, a logit's `σ(d)`.
#[derive(Clone, Copy)]
enum Link {
  Log,
  Logit,
}

impl Link {
  fn parameter(self, d: f64) -> f64 {
    match self {
      Self::Log => d.exp(),
      Self::Logit => 1.0 / (1.0 + (-d).exp()),
    }
  }

  fn coordinate(self, parameter: f64) -> f64 {
    match self {
      Self::Log => parameter.ln(),
      Self::Logit => (parameter / (1.0 - parameter)).ln(),
    }
  }

  /// The parameter that is zero at the end `at` of a box about `middle`, at `value`.
  fn vanishing(self, at: f64, middle: f64, value: f64) -> f64 {
    self.parameter((middle - at).signum() * (value - middle))
  }
}

/// A limit the family declares along a coordinate: its place, word and name, a logarithm held in
/// product with it, and what is zero there: its own parameter by `link`, the weights `gone`.
pub(super) struct Limit {
  pub(super) at: f64,
  word: Word,
  names: Option<usize>,
  pub(super) held: Option<usize>,
  link: Option<Link>,
  gone: Vec<usize>,
}

impl Limit {
  /// The names of what is zero at the limit: its declared weights', or its own.
  pub(super) fn names(&self, coordinate: usize, weights: &[Weight]) -> Vec<usize> {
    if self.gone.is_empty() {
      return vec![self.names.unwrap_or(coordinate)];
    }
    let names = self.gone.iter().map(|weight| weights[*weight].names);
    names.collect()
  }

  /// Whether a fit as good at the limit stops at a bound, not at a parameter left unidentified.
  pub(super) fn bounds(&self) -> bool {
    matches!(self.word, Word::Bound)
  }

  /// Whether each weight that is zero at the limit is among the `count` the family declares.
  pub(super) fn declared(&self, count: usize) -> bool {
    self.gone.iter().all(|weight| *weight < count)
  }

  /// Whether `value` rests on the limit: within the check's first step of it in the chart, or,
  /// for a bound, in the coordinate's own parameter, which no step of the check tells from zero.
  pub(super) fn rests(&self, coordinate: &Coordinate, value: f64) -> bool {
    let middle = 0.5 * (coordinate.low + coordinate.high);
    let own = self.link.filter(|_| self.bounds());
    let zero = |value: f64| own.map(|link| link.vanishing(self.at, middle, value));
    let gone = |(here, end): (f64, f64)| rests(here, end, 1.0);
    rests((value - self.at).abs(), 0.0, coordinate.scale)
      || zero(value).zip(zero(self.at)).is_some_and(gone)
  }
}

/// One coordinate of a search: the size it varies on, the crate's own bounds on it, and the
/// limits of the family along it.
pub(crate) struct Coordinate {
  pub(super) scale: f64,
  pub(super) low: f64,
  pub(super) high: f64,
  pub(super) limits: Vec<Limit>,
  /// The others follow it down a valley to its limit, where a simplex stops short.
  pub(super) valley: bool,
}

impl Coordinate {
  fn within(scale: f64, low: f64, high: f64) -> Self {
    Self {
      scale,
      low,
      high,
      limits: Vec::new(),
      valley: false,
    }
  }

  /// A location of a sample centred at `centre` with spread `spread`, held within `1/ε` spreads.
  pub(crate) fn location(centre: f64, spread: f64) -> Self {
    let reach = spread / f64::EPSILON;
    Self::within(spread, centre - reach, centre + reach)
  }

  /// A location held within `reach` spreads of `centre`, where a family's own parameters cannot
  /// hold a law past them.
  pub(crate) fn location_within(centre: f64, spread: f64, reach: f64) -> Self {
    Self::within(spread, centre - reach * spread, centre + reach * spread)
  }

  /// The logarithm of a scale whose natural size is `e^centre`.
  pub(crate) fn log(centre: f64) -> Self {
    Self::within(1.0, centre - FOLDS, centre + FOLDS)
  }

  /// A logarithm held between `low` and `high`, where a family's own parameter bounds it.
  pub(crate) fn log_within(low: f64, high: f64) -> Self {
    Self::within(1.0, low, high)
  }

  /// The logarithm of a shape: its far end is the law's limit, which leaves it unidentified,
  /// and its near end the shape's own bound.
  pub(crate) fn shape(centre: f64) -> Self {
    let (low, high) = (centre - SHAPE_FOLDS, centre + SHAPE_FOLDS);
    let limit = |at: f64, word: Word| Limit {
      at,
      word,
      names: None,
      held: None,
      link: Some(Link::Log),
      gone: Vec::new(),
    };
    Self {
      limits: vec![limit(high, Word::Unidentified), limit(low, Word::Bound)],
      valley: true,
      ..Self::within(1.0, low, high)
    }
  }

  /// The logarithm with its low end a limit: the parameter vanishes there, and the logarithm
  /// `orphan` is not identified, the data telling their product alone.
  pub(crate) fn fading(mut self, orphan: usize) -> Self {
    self.limits.push(Limit {
      at: self.low,
      word: Word::Unidentified,
      names: Some(orphan),
      held: Some(orphan),
      link: Some(Link::Log),
      gone: Vec::new(),
    });
    self
  }

  /// The logarithm with its low end a limit where the family loses `orphan`, not identified there.
  pub(crate) fn vanishing(mut self, orphan: usize) -> Self {
    self.limits.push(Limit {
      at: self.low,
      word: Word::Unidentified,
      names: Some(orphan),
      held: None,
      link: Some(Link::Log),
      gone: Vec::new(),
    });
    self
  }

  /// The logarithm with its high end a limit where the family loses `orphan`, not identified there.
  pub(crate) fn diverging(mut self, orphan: usize) -> Self {
    self.limits.push(Limit {
      at: self.high,
      word: Word::Unidentified,
      names: Some(orphan),
      held: None,
      link: Some(Link::Log),
      gone: Vec::new(),
    });
    self
  }

  /// A logit within `reach` whose ends are bounds: of the name, the link and the weights of each.
  fn ends(reach: f64, link: Option<Link>, below: End, above: End) -> Self {
    let limit = |at: f64, (names, gone): End| Limit {
      at,
      word: Word::Bound,
      names,
      held: None,
      link,
      gone,
    };
    Self {
      limits: vec![limit(-reach, below), limit(reach, above)],
      ..Self::within(1.0, -reach, reach)
    }
  }

  /// A logit, or half of one, within `reach`: each end is the bound of the parameter it names,
  /// where the share or what it leaves is zero.
  pub(crate) fn share(reach: f64, below: usize, above: usize) -> Self {
    let own = |names: usize| (Some(names), Vec::new());
    Self::ends(reach, Some(Link::Logit), own(below), own(above))
  }

  /// A share that is the total of weights the family declares: its low end is the zero of each
  /// of them, by their places, and its high end the bound `above` names.
  pub(crate) fn total(reach: f64, below: Vec<usize>, above: usize) -> Self {
    let above = (Some(above), Vec::new());
    Self::ends(reach, Some(Link::Logit), (None, below), above)
  }

  /// A logit that splits a total between weights the family declares: each end is the zero of
  /// the weights listed for it, by their places among the declared.
  pub(crate) fn split(reach: f64, below: Vec<usize>, above: Vec<usize>) -> Self {
    Self::ends(reach, None, (None, below), (None, above))
  }

  /// A coordinate of unit size that the objective bounds itself.
  pub(crate) fn free() -> Self {
    Self::within(1.0, f64::NEG_INFINITY, f64::INFINITY)
  }

  /// The limit the coordinate's bound at `value` is, if the family declares one there.
  pub(super) fn limit(&self, value: f64) -> Option<&Limit> {
    self.limits.iter().find(|limit| limit.at == value)
  }

  /// The names of the bound that the end `value` of coordinate `i` is: its limit's, or with none
  /// declared there its own place, where a chart puts a coordinate whose end is its own bound.
  pub(super) fn bound(&self, i: usize, value: f64, weights: &[Weight]) -> Vec<usize> {
    self
      .limit(value)
      .map_or_else(|| vec![i], |limit| limit.names(i, weights))
  }
}

/// The name an end of a logit words, and the declared weights that are zero there.
type End = (Option<usize>, Vec<usize>);

/// The reach of a logit: past it the share is `0` or `1` to the spacing of the doubles.
pub(crate) const LOGIT: f64 = FOLDS;

/// A parameter's value at a point of the chart.
type Value<'a> = Box<dyn Fn(&[f64]) -> f64 + 'a>;

/// The point where a parameter is the value given, the rest as its limit's pin holds it; `None`
/// outside the family's region.
type Move<'a> = Box<dyn Fn(&[f64], f64) -> Option<Vec<f64>> + 'a>;

/// The point where a parameter carries a total, the rest as at the point given.
pub(crate) type Far<'a> = Box<dyn Fn(&[f64]) -> Vec<f64> + 'a>;

/// A parameter that is zero at a limit. A chart's slope vanishes at a coordinate's end whatever
/// the parameter's does, so the first-order check also steps along the parameter.
pub(crate) struct Parameter<'a> {
  pub(crate) of: Value<'a>,
  pub(crate) moved: Move<'a>,
  pub(crate) axis: Axis,
  /// The point where it carries the whole total it shares with others of its kind, where a
  /// family declares such a kind.
  pub(crate) far: Option<Far<'a>>,
}

impl Parameter<'_> {
  /// Whether the parameter rests on its low end at `at`.
  pub(super) fn rests(&self, at: &[f64]) -> bool {
    rests((self.of)(at), self.axis.low, self.axis.scale)
  }
}

/// A weight the family declares, zero on a bound of its region, and its name's place among the
/// fit's words.
pub(crate) struct Weight<'a> {
  pub(crate) parameter: Parameter<'a>,
  pub(crate) names: usize,
}

/// The parameter of each limit that is one coordinate's end, from the coordinate's link.
pub(super) fn own(coordinates: &[Coordinate]) -> Vec<Parameter<'_>> {
  let mut parameters = Vec::new();
  for (i, coordinate) in coordinates.iter().enumerate() {
    let middle = 0.5 * (coordinate.low + coordinate.high);
    let mut share = false;
    for limit in &coordinate.limits {
      let Some(link) = limit.link else {
        continue;
      };
      // A logit's two ends are one share's zero and one: the walk along it reads both.
      if matches!(link, Link::Logit) && std::mem::replace(&mut share, true) {
        continue;
      }
      let inward = (middle - limit.at).signum();
      let parameter = move |value: f64| link.vanishing(limit.at, middle, value);
      let moved = move |at: &[f64], to: f64| {
        let mut moved = at.to_vec();
        moved[i] = middle + inward * link.coordinate(to);
        if let Some(held) = limit.held {
          moved[held] += at[i] - moved[i];
        }
        Some(moved)
      };
      parameters.push(Parameter {
        of: Box::new(move |at: &[f64]| parameter(at[i])),
        moved: Box::new(moved),
        axis: Axis {
          low: parameter(limit.at),
          high: parameter(2.0 * middle - limit.at),
          scale: 1.0,
        },
        far: None,
      });
    }
  }
  parameters
}
