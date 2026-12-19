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
/// `reach` either side and `most` in all, and the two `4^k reach ≤ far` places off for `k ≥ 1`.
pub(crate) fn refit_round<L>(
  read: &mut [Option<(f64, L)>],
  nearest: usize,
  (reach, most, far): (usize, usize, usize),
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
  let low = |place: usize| read[place].as_ref().map_or(NO_VALUE, |(low, _)| *low);
  let lower = |a: usize, b: usize| if low(b) < low(a) { b } else { a };
  rungs.into_iter().fold(best, lower)
}
