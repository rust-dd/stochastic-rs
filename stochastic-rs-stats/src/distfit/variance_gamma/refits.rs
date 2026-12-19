//! Rounds of variance gamma refits: the seats a round refits the law at, and the lowest of them.

use std::iter::successors;

use crate::optim::search::NO_VALUE;

/// The place of the lowest refit beside `centre`, each seat's read once by `refit` from its inner
/// neighbour's: on from each lower one until `reach` are read on both its sides, or `most` here.
pub(crate) fn climb<L>(
  read: &mut [Option<(f64, L)>],
  centre: usize,
  (reach, most): (usize, usize),
  mut refit: impl FnMut(usize, Option<(usize, &L)>) -> (f64, L),
) -> usize {
  let last = read.len() - 1;
  let (mut best, mut left) = (centre, most);
  loop {
    let (down, up) = (best.saturating_sub(reach), (best + reach).min(last));
    let below = (down..best).rev().map(|place| (place, place + 1));
    let above = (best + 1..=up).map(|place| (place, place - 1));
    for (place, inner) in [(best, best)].into_iter().chain(below).chain(above) {
      if read[place].is_some() {
        continue;
      }
      if left == 0 {
        break;
      }
      let fitted = refit(place, read[inner].as_ref().map(|(_, law)| (inner, law)));
      read[place] = Some(fitted);
      left -= 1;
    }
    let cost = |place: usize| {
      read[place]
        .as_ref()
        .map_or(f64::INFINITY, |(cost, _)| *cost)
    };
    let next = (down..=up).fold(
      best,
      |low, place| if cost(place) < cost(low) { place } else { low },
    );
    if next == best || left == 0 {
      return next;
    }
    best = next;
  }
}

/// One round of refits: the place of the lowest among the seats a climb from `nearest` reads,
/// `reach` either side and `most` in all, the two `4^k reach ≤ far` places off for `k ≥ 1`, and
/// the `count` lowest dips of `held` within `far` places that neither read.
pub(crate) fn refit_round<L>(
  read: &mut [Option<(f64, L)>],
  nearest: usize,
  (reach, most, far, count): (usize, usize, usize, usize),
  held: impl Fn(usize) -> (f64, L),
  mut refit: impl FnMut(usize, Option<(usize, &L)>) -> (f64, L),
) -> usize {
  let strides = successors(Some(4 * reach), |step| Some(4 * step));
  let rungs = strides.take_while(|step| *step <= far).flat_map(|step| {
    let above = Some(nearest + step).filter(|place| *place < read.len());
    [nearest.checked_sub(step), above]
  });
  let rungs = rungs.flatten().collect::<Vec<_>>();
  for place in &rungs {
    if read[*place].is_none() {
      read[*place] = Some(refit(*place, None));
    }
  }
  let best = climb(read, nearest, (reach, most), &mut refit);
  let mut compared = rungs;
  if count > 0 {
    let (screened, (lowest, reading)) = dips(read, nearest, (far, count), held);
    for place in &screened {
      read[*place] = Some(refit(*place, None));
    }
    // The lowest reading, a dip, is refitted from itself where unread; a read seat keeps the lower.
    if read[lowest]
      .as_ref()
      .is_some_and(|(low, _)| reading.0 < *low)
    {
      read[lowest] = Some(reading);
    }
    compared.extend(screened);
    compared.push(lowest);
  }
  let low = |place: usize| read[place].as_ref().map_or(NO_VALUE, |(low, _)| *low);
  let lower = |a: usize, b: usize| if low(b) < low(a) { b } else { a };
  compared.into_iter().fold(best, lower)
}

/// The `count` lowest unread places within `far` of `nearest` whose `held` reading has a value no
/// higher than either neighbour's there, the lower first among equals; and the lowest reading.
pub(crate) fn dips<L>(
  read: &[Option<(f64, L)>],
  nearest: usize,
  (far, count): (usize, usize),
  held: impl Fn(usize) -> (f64, L),
) -> (Vec<usize>, (usize, (f64, L))) {
  let (low, high) = (
    nearest.saturating_sub(far),
    (nearest + far).min(read.len() - 1),
  );
  let mut reading = (low..=high).map(held).collect::<Vec<_>>();
  let at = |place: usize| reading[place - low].0;
  let dip = |place: usize| {
    let before = place == low || at(place) <= at(place - 1);
    let after = place == high || at(place) <= at(place + 1);
    at(place) < NO_VALUE && before && after
  };
  let mut dips = (low..=high)
    .filter(|place| read[*place].is_none() && dip(*place))
    .collect::<Vec<_>>();
  dips.sort_by(|a, b| at(*a).total_cmp(&at(*b)).then(a.cmp(b)));
  dips.truncate(count);
  let lowest = (low..=high).min_by(|a, b| at(*a).total_cmp(&at(*b)));
  let lowest = lowest.expect("a place within reach");
  (dips, (lowest, reading.swap_remove(lowest - low)))
}
