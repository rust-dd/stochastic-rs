use super::limits::pin_end;
use super::limits::screened;
use super::*;

fn search(objective: impl Fn(&[f64]) -> f64, coordinates: &[Coordinate]) -> Found {
  let start = vec![vec![0.0; coordinates.len()]];
  minimise(
    objective,
    by_differences,
    &[&start],
    &[],
    coordinates,
    &[],
    1000,
  )
}

fn pair() -> [Coordinate; 2] {
  [Coordinate::location(0.0, 1.0), Coordinate::log(0.0)]
}

#[test]
fn a_minimum_inside_the_bounds_converges() {
  let bowl = |p: &[f64]| 10.0 + 50.0 * (p[0] - 0.3).powi(2) + 50.0 * (p[1] - 0.2).powi(2);
  let found = search(bowl, &pair());
  assert!(
    found.stop.converged(),
    "{}",
    found.stop.message(&["a", "b"])
  );
  // The check's `1e-7` in the cost is `√(1e-7/50)` in a coordinate.
  assert!((found.at[0] - 0.3).abs() < 5e-5 && (found.at[1] - 0.2).abs() < 5e-5);
}

fn shaped() -> [Coordinate; 2] {
  [Coordinate::location(0.0, 1.0), Coordinate::shape(0.0)]
}

/// A valley along `p₀ = p₁` that falls `1e-3` in all to the shape's limit: a step along the
/// shape alone climbs the valley's wall, and the fit pinned at the limit is as low.
#[test]
fn a_limit_that_fits_as_well_is_not_identified() {
  let valley = |p: &[f64]| 10.0 + 50.0 * (p[0] - p[1]).powi(2) + 1e-3 * (-p[1]).exp();
  let found = search(valley, &shaped());
  assert_eq!(found.stop.message(&["mu", "eta"]), "eta is not identified");
}

/// A shelf half a unit above the minimum is no fit as good: wide, and identified.
#[test]
fn a_limit_that_fits_worse_is_identified() {
  let shelf = |p: &[f64]| 10.0 + 50.0 * (p[0] - 0.3).powi(2) + 0.5 * (1.0 - (-p[1] * p[1]).exp());
  let found = search(shelf, &shaped());
  assert!(
    found.stop.converged(),
    "{}",
    found.stop.message(&["mu", "eta"])
  );
}

#[test]
fn a_cost_falling_to_the_crate_bound_stops_at_it() {
  let slide = |p: &[f64]| 10.0 + 50.0 * (p[0] - 0.3).powi(2) - p[1];
  let found = search(slide, &pair());
  assert_eq!(
    found.stop.message(&["mu", "sigma"]),
    "stopped at the bound of sigma"
  );
}

/// Rosenbrock's valley in thirty coordinates outlasts the simplex's cap; wherever the finisher
/// then takes the point, a capped search is no convergence.
#[test]
fn a_capped_search_is_not_converged() {
  let valley = |p: &[f64]| {
    let link = |w: &[f64]| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2);
    p.windows(2).map(link).sum::<f64>()
  };
  let coordinates = [(); 30].map(|()| Coordinate::free());
  let start = vec![vec![-1.2; 30]];
  let found = minimise(
    valley,
    by_differences,
    &[&start],
    &[],
    &coordinates,
    &[],
    1000,
  );
  assert_eq!(found.stop.message(&["p"; 30]), "iteration cap reached");
}

fn rosenbrock(p: &[f64]) -> f64 {
  let link = |w: &[f64]| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2);
  p.windows(2).map(link).sum::<f64>()
}

/// A capped search no finisher completes, in thirty coordinates.
fn unfinished(objective: impl Fn(&[f64]) -> f64) -> Found {
  let coordinates = [(); 30].map(|()| Coordinate::free());
  let as_it_is = |_: &dyn Fn(&[f64]) -> f64, p: Vec<f64>| (p, 0);
  minimise(
    objective,
    as_it_is,
    &[&[vec![-1.2; 30]]],
    &[],
    &coordinates,
    &[],
    1000,
  )
}

/// The cap is the search's stop, named before what the check finds beside its point.
#[test]
fn a_capped_search_the_check_fails_reads_the_cap() {
  let found = unfinished(rosenbrock);
  assert!(rosenbrock(&found.at) > 1.0, "{}", rosenbrock(&found.at));
  assert_eq!(found.stop.message(&["p"; 30]), "iteration cap reached");
}

/// The last round's gain is not left behind: the answer is the lowest point evaluated.
#[test]
fn the_lowest_point_seen_is_returned() {
  let lowest = std::cell::Cell::new(f64::INFINITY);
  let found = unfinished(|p| {
    let cost = rosenbrock(p);
    lowest.set(lowest.get().min(cost));
    cost
  });
  assert_eq!(rosenbrock(&found.at), lowest.get());
}

/// Along the shape the cost climbs `0.05` three units out and ends `0.01` under the estimate's
/// at the limit: the limit law fits better, whatever lies between.
#[test]
fn a_limit_that_fits_as_well_across_a_rise_reads_its_name() {
  let hill = |p: &[f64]| {
    let v = (p[1] / 3.0).powi(2);
    10.0 + 50.0 * (p[0] - 0.3).powi(2) + 0.05 * v * (1.0 - v).exp() - 0.01 * (1.0 - (-v).exp())
  };
  let found = search(hill, &shaped());
  assert_eq!(found.stop.message(&["mu", "eta"]), "eta is not identified");
}

/// A shelf of height `c` above the minimum, the cost at the limit: a thousandth fits as well,
/// two hundredths do not.
#[test]
fn a_limit_reads_its_name_under_five_thousandths_and_not_above() {
  let shelf =
    |c: f64| move |p: &[f64]| 10.0 + 50.0 * (p[0] - 0.3).powi(2) + c * (1.0 - (-p[1] * p[1]).exp());
  let words = [1e-3, 2e-2].map(|c| search(shelf(c), &shaped()).stop.message(&["mu", "eta"]));
  assert_eq!(words, ["eta is not identified", "converged"]);
}

/// Past five units the cost has no value: no law to fit as well.
#[test]
fn a_limit_without_a_value_is_no_fit() {
  let walled = |p: &[f64]| {
    let flat = 10.0 + 50.0 * (p[0] - 0.3).powi(2) + 1e-4 * (1.0 - (-p[1] * p[1]).exp());
    if p[1].abs() > 5.0 { NO_VALUE } else { flat }
  };
  assert!(search(walled, &shaped()).stop.converged());
}

/// Thirty capped coordinates and a flat shape beside them: the name comes before the cap.
#[test]
fn a_named_stop_comes_before_the_cap() {
  let mut coordinates = (0..30).map(|_| Coordinate::free()).collect::<Vec<_>>();
  coordinates.push(Coordinate::shape(0.0));
  let as_it_is = |_: &dyn Fn(&[f64]) -> f64, p: Vec<f64>| (p, 0);
  let mut start = vec![-1.2; 30];
  start.push(0.0);
  let found = minimise(
    |p| rosenbrock(&p[..30]),
    as_it_is,
    &[&[start]],
    &[],
    &coordinates,
    &[],
    1000,
  );
  let mut names = vec!["p"; 30];
  names.push("eta");
  assert_eq!(found.stop.message(&names), "eta is not identified");
}

/// The model's standard error of the shape is `0.1` in the bowl and `22` on the shelf: the
/// limit is 180 errors from the first, and under one from the second.
#[test]
fn the_screen_skips_a_limit_far_in_standard_errors_and_reads_a_near_one() {
  let bowl = |p: &[f64]| 10.0 + 50.0 * (p[0] - 0.3).powi(2) + 50.0 * p[1] * p[1];
  let shelf = |p: &[f64]| 10.0 + 50.0 * (p[0] - 0.3).powi(2) + 1e-3 * (1.0 - (-p[1] * p[1]).exp());
  let (coordinates, at) = (shaped(), [0.3, 0.0]);
  assert_eq!(screened(&bowl, &at, &coordinates), [false, false]);
  assert_eq!(screened(&shelf, &at, &coordinates), [false, true]);
}

/// `a + |end − a|` rounds one unit past this end, out of the box, where the limit has no value.
#[test]
fn a_pin_ends_on_its_limit_where_the_sum_rounds_past_it() {
  let coordinates = [Coordinate::log(-4.605552875147711).diverging(0)];
  let (limit, high) = (&coordinates[0].limits[0], coordinates[0].high);
  assert_eq!(pin_end(limit, 0, &[8.531136152376552], &coordinates), high);
}

/// A held limit with the room to reach its end ends on it; with less, the room short of it.
#[test]
fn a_held_pin_ends_on_its_limit_or_its_room_short_of_it() {
  let coordinates = [Coordinate::log(28.3).fading(1), Coordinate::log(0.0)];
  let (limit, low) = (&coordinates[0].limits[0], coordinates[0].low);
  assert_eq!(pin_end(limit, 0, &[32.0, -30.0], &coordinates), low);
  assert_eq!(pin_end(limit, 0, &[32.0, 0.0], &coordinates), 14.0);
}

/// A cost that falls to the low end of two shares: a corner, whose stop names each bound.
#[test]
fn a_point_resting_on_two_bounds_names_both() {
  let coordinates = [0, 1].map(|i| Coordinate::share(LOGIT, i, i));
  let share = |v: f64| 1.0 / (1.0 + (-v).exp());
  let found = search(|p| 10.0 + share(p[0]) + share(p[1]), &coordinates);
  assert_eq!(
    found.stop.message(&["a", "b"]),
    "stopped at the bound of a and b"
  );
}

/// A pocket `1e-3` deep beside the high end of a share whose place is not its name's, entered by
/// a step in the chart alone; the finisher holds the share on its end, and the check names it.
#[test]
fn a_bound_the_check_reads_has_its_limits_name() {
  let coordinates = [
    Coordinate::location(0.0, 1.0),
    Coordinate::log(0.0),
    Coordinate::share(LOGIT, 3, 4),
  ];
  let pocket = |share: f64| {
    if share > LOGIT - 0.1 && share < LOGIT {
      -1e-3
    } else {
      0.0
    }
  };
  let cost = |p: &[f64]| 10.0 + 10.0 * (p[0] - 1.0).powi(2) + p[1] * p[1] + pocket(p[2]);
  let held = |_: &dyn Fn(&[f64]) -> f64, _: Vec<f64>| (vec![1.0, 0.0, LOGIT], 1);
  let found = minimise_from(cost, held, &[0.0; 3], 1, &coordinates, 1000);
  let words = ["mu", "omega", "alpha[1]", "beta[1]", "persistence"];
  assert_eq!(
    found.stop.message(&words),
    "stopped at the bound of persistence"
  );
}

/// A total of one declared weight, each `2e-9` from zero at sixteen logits short of an end: no
/// limit is read, and the weight or what the total leaves is named; at `4.5e-5` neither is.
#[test]
fn a_weight_or_a_share_the_check_cannot_tell_from_zero_names_its_bound() {
  let coordinates = [Coordinate::total(LOGIT, vec![0], 1)];
  let parameter = Parameter {
    of: Box::new(|p: &[f64]| 1.0 / (1.0 + (-p[0]).exp())),
    moved: Box::new(|_: &[f64], _: f64| None),
    axis: Axis {
      low: 0.0,
      high: f64::INFINITY,
      scale: 1.0,
    },
    far: None,
  };
  let weight = Weight {
    parameter,
    names: 0,
  };
  let weights = [weight];
  let word = |at: f64| {
    let stop = named(&[], &[at], &coordinates, &weights);
    stop.map(|stop| stop.message(&["weight", "total"]))
  };
  assert_eq!(
    word(-20.0).as_deref(),
    Some("stopped at the bound of weight")
  );
  assert_eq!(word(20.0).as_deref(), Some("stopped at the bound of total"));
  assert_eq!([word(-10.0), word(10.0)], [None, None]);
}

/// A split whose weights no one declares would have limits that no parameter reads.
#[test]
#[should_panic(expected = "a split's weights are declared")]
fn a_split_whose_weights_are_not_declared_is_refused() {
  search(
    |p| p[0] * p[0],
    &[Coordinate::split(LOGIT, vec![0], vec![1])],
  );
}

/// One walk along a share reads both of its ends: at the high one the share's own logit rounds
/// to `36.04`, past the box, and the point is held on it.
#[test]
fn a_share_is_walked_once_and_read_at_both_ends() {
  let coordinates = [Coordinate::share(LOGIT, 0, 0)];
  let own = chart::own(&coordinates);
  assert_eq!(own.len(), 1);
  let share = |v: f64| 1.0 / (1.0 + (-v).exp());
  let cost = |p: &[f64]| 10.0 + (share(p[0]) - 0.5).powi(2);
  let boxed = boxed(&cost, &coordinates);
  let chart = Chart {
    coordinates: &coordinates,
    parameters: &own.iter().collect::<Vec<_>>(),
    weights: &[],
    terms: 1000,
    cap: CAP,
  };
  for end in [-LOGIT, LOGIT] {
    let lower = released(&boxed, &[end], &chart).expect("a gain off the end");
    assert!(boxed(&lower) < boxed(&[end]) - 1e-7, "{lower:?}");
  }
}

/// Three weights on a stick, the last two of one kind. The rest of the stick on the second costs
/// ten, and on the third `0.08` less across a rise of `0.6`: a second minimum, at `9.9195`.
#[test]
fn a_weight_at_rest_is_read_where_it_carries_its_kinds_total() {
  let share = |v: f64| 1.0 / (1.0 + (-v).exp());
  let weights = move |p: &[f64]| {
    let (second, third) = (share(p[0]), share(p[1]));
    [
      (1.0 - second) * (1.0 - third),
      second,
      (1.0 - second) * third,
    ]
  };
  let place = |w: [f64; 3]| vec![(w[1] / (w[0] + w[2])).ln(), (w[2] / w[0]).ln()];
  let cost = move |p: &[f64]| {
    let [first, second, third] = weights(p);
    10.0 + 5.0 * (first - 0.2).powi(2) + 4.0 * second * third - 0.1 * third
  };
  let parameter = |k: usize| Parameter {
    of: Box::new(move |p: &[f64]| weights(p)[k]),
    moved: Box::new(move |p: &[f64], to: f64| {
      let mut moved = weights(p);
      moved[k] = to;
      Some(place(moved))
    }),
    axis: Axis {
      low: 0.0,
      high: f64::INFINITY,
      scale: 1.0,
    },
    far: (k > 0).then(|| -> Far<'static> {
      Box::new(move |p: &[f64]| {
        let now = weights(p);
        let mut far = [now[0], 0.0, 0.0];
        far[k] = now[1] + now[2];
        place(far)
      })
    }),
  };
  let weight = |k: usize| Weight {
    parameter: parameter(k),
    names: k,
  };
  let coordinates = [
    Coordinate::split(LOGIT, vec![1], vec![0, 2]),
    Coordinate::split(LOGIT, vec![2], vec![0]),
  ];
  let start = [place([0.2, 0.7, 0.1])];
  let declared = [0, 1, 2].map(weight);
  let found = minimise(
    cost,
    by_differences,
    &[&start],
    &[],
    &coordinates,
    &declared,
    1000,
  );
  let [first, second, third] = weights(&found.at);
  assert!(
    second < 1e-6 && (cost(&found.at) - 9.9195).abs() < 1e-6,
    "{first} {second} {third}: {}",
    cost(&found.at)
  );
}

/// The cover read after a fit is the cover the search reads itself, one point and one count, and
/// it leaves out the start the fit began from.
#[test]
fn a_cover_read_after_a_fit_is_the_searchs_own() {
  let coordinates = [Coordinate::free()];
  let (start, cover) = ([vec![-1.5]], [vec![2.9]]);
  let both = [start[0].clone(), cover[0].clone()];
  for deep in [2.0, 0.5] {
    let search = |cover: &[Vec<f64>]| {
      let groups = [&start[..]];
      minimise(
        wells(deep),
        by_differences,
        &groups,
        cover,
        &coordinates,
        &[],
        1000,
      )
    };
    let whole = search(&cover);
    for starts in [&cover[..], &both[..]] {
      let fit = search(&[]);
      assert_eq!(fit.from, start[0]);
      let after = covered(wells(deep), by_differences, fit, starts, &coordinates, 1000);
      assert_eq!((&after.at, after.iterations), (&whole.at, whole.iterations));
    }
  }
}

/// Started on the high end of a share, a finisher's differences step off the box and it takes
/// no step: held on that end it moves the rest, and the check is left to read the end.
#[test]
fn a_finisher_started_on_an_end_of_its_box_moves_the_rest() {
  let coordinates = [
    Coordinate::location(0.0, 1.0),
    Coordinate::share(LOGIT, 1, 1),
  ];
  let cost = |p: &[f64]| 10.0 + 50.0 * (p[0] - 0.3).powi(2) + 1e-2 * (p[1] - 30.0).powi(2);
  let boxed = boxed(&cost, &coordinates);
  let (at, steps) = within(&boxed, &by_differences, vec![0.0, LOGIT], &coordinates);
  assert!(
    steps > 0 && (at[0] - 0.3).abs() < 1e-4 && at[1] == LOGIT,
    "{at:?} after {steps}"
  );
}

/// A stage that ran into its cap hands on no converged point, and says so.
#[test]
fn a_capped_stage_is_reported() {
  let coordinates = [(); 30].map(|()| Coordinate::free());
  let as_it_is = |_: &dyn Fn(&[f64]) -> f64, p: Vec<f64>| (p, 0);
  let (_, _, capped) = descend(rosenbrock, as_it_is, &[vec![-1.2; 30]], &coordinates);
  assert!(capped);
  let (_, _, capped) = descend(|p| p[0] * p[0], as_it_is, &[vec![1.0]], &coordinates[..1]);
  assert!(!capped);
  assert_eq!(
    Stop::Converged.after(true).message(&[]),
    "iteration cap reached"
  );
  assert_eq!(
    Stop::NotStationary.after(true).message(&[]),
    "not stationary"
  );
}

/// Toward the limit the pin crosses a basin `0.95` deep at six units; the limit itself is `0.44`
/// under the first estimate. The search starts again in the basin and ends there.
#[test]
fn a_search_restarts_from_a_fit_on_the_path_below_the_limit() {
  let basin = |p: &[f64]| {
    let near = 0.05 * (1.0 - (-p[1] * p[1]).exp());
    let deep = (-(p[1] - 6.0).powi(2) / 8.0).exp();
    let far = 0.5 / (1.0 + (14.0 - p[1]).exp());
    10.0 + 50.0 * (p[0] - 0.3).powi(2) + near - deep - far
  };
  let found = search(basin, &shaped());
  assert!((found.at[1] - 6.0).abs() < 0.5, "{:?}", found.at);
  assert!(
    found.stop.converged(),
    "{}",
    found.stop.message(&["mu", "eta"])
  );
}

/// Wells at `-17, -15, -11, -3, 13`, each deeper and each on the pin's way from the one before
/// alone: four searches find a lower well, and the fourth has no restart left.
#[test]
fn a_search_out_of_restarts_returns_the_lower_fit_and_is_not_stationary() {
  let wells = [-17.0, -15.0, -11.0, -3.0, 13.0];
  let stairs = |p: &[f64]| {
    let well =
      |(k, at): (usize, &f64)| (0.5 + 0.05 * k as f64) * (-2.0 * (p[1] - at).powi(2)).exp();
    10.0 + 50.0 * (p[0] - 0.3).powi(2) - wells.iter().enumerate().map(well).sum::<f64>()
  };
  let start = [vec![0.3, -17.0]];
  let found = minimise(stairs, by_differences, &[&start], &[], &shaped(), &[], 1000);
  assert_eq!(
    (
      found.stop.message(&["mu", "eta"]).as_str(),
      found.at[1].round()
    ),
    ("not stationary", 13.0)
  );
}

/// A well of depth one at `-2` and one of depth `deep` at `2`.
fn wells(deep: f64) -> impl Fn(&[f64]) -> f64 {
  move |p: &[f64]| {
    10.0 - (-4.0 * (p[0] + 2.0).powi(2)).exp() - deep * (-4.0 * (p[0] - 2.0).powi(2)).exp()
  }
}

/// Two wells, the shallow one under the better start: the descent from the other group ends
/// lower and is kept; between equal wells the best start's own stays.
#[test]
fn a_descent_from_another_group_is_kept_only_where_it_ends_lower() {
  let coordinates = [Coordinate::free()];
  let (near, far) = ([vec![-1.5]], [vec![2.9]]);
  let groups = [&near[..], &far[..]];
  let lower = minimise(
    wells(2.0),
    by_differences,
    &groups,
    &[],
    &coordinates,
    &[],
    1000,
  );
  assert!(
    (lower.at[0] - 2.0).abs() < 1e-3 && lower.stop.converged(),
    "{:?}",
    lower.at
  );
  let equal = minimise(
    wells(1.0),
    by_differences,
    &groups,
    &[],
    &coordinates,
    &[],
    1000,
  );
  assert!(
    (equal.at[0] + 2.0).abs() < 1e-3 && equal.stop.converged(),
    "{:?}",
    equal.at
  );
}

/// A cover start whose simplex ends in the deeper well is searched and its answer kept; one that
/// ends in the shallower well adds its simplex's iterations and nothing else.
#[test]
fn a_cover_start_is_searched_only_where_its_simplex_ends_lower() {
  let coordinates = [Coordinate::free()];
  let (start, cover) = ([vec![-1.5]], [vec![2.9]]);
  let found = |deep: f64, cover: &[Vec<f64>]| {
    let groups = [&start[..]];
    minimise(
      wells(deep),
      by_differences,
      &groups,
      cover,
      &coordinates,
      &[],
      1000,
    )
  };
  let lower = found(2.0, &cover);
  assert!(
    (lower.at[0] - 2.0).abs() < 1e-3 && lower.stop.converged(),
    "{:?}",
    lower.at
  );
  let (alone, higher) = (found(0.5, &[]), found(0.5, &cover));
  assert_eq!(higher.at, alone.at);
  assert!(higher.stop.converged() && alone.stop.converged());
  assert!(higher.iterations > alone.iterations);
  let (_, simplex, _) = descend(wells(0.5), by_differences, &cover, &coordinates);
  assert_eq!(higher.iterations, alone.iterations + simplex);
}
