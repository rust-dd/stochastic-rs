use rand::Rng;

use super::Deterministic;
use super::SeedExt;
use super::SimdRng;
use super::Unseeded;

#[test]
fn f64_in_range() {
  let mut rng = SimdRng::new();
  let mut vals = [0.0_f64; 8];
  for _ in 0..1000 {
    rng.fill_uniform_f64(&mut vals);
    for v in vals {
      assert!((0.0..1.0).contains(&v), "f64 out of range: {v}");
    }
  }
}

#[test]
fn f32_in_range() {
  let mut rng = SimdRng::new();
  let mut vals = [0.0_f32; 8];
  for _ in 0..1000 {
    rng.fill_uniform_f32(&mut vals);
    for v in vals {
      assert!((0.0..1.0).contains(&v), "f32 out of range: {v}");
    }
  }
}

#[test]
fn rng_core_works() {
  let mut rng = SimdRng::new();
  let a = rng.next_u64();
  let b = rng.next_u64();
  assert_ne!(a, b);
}

#[test]
fn next_global_seed_unique_across_threads() {
  use std::collections::HashSet;
  // 300k > SEED_BLOCK_LEN forces several block re-reservations per thread.
  let handles: Vec<_> = (0..8)
    .map(|_| {
      std::thread::spawn(|| {
        (0..300_000)
          .map(|_| super::next_global_seed())
          .collect::<Vec<u64>>()
      })
    })
    .collect();
  let mut seen = HashSet::new();
  for h in handles {
    for s in h.join().unwrap() {
      assert!(seen.insert(s), "duplicate seed {s:#x}");
    }
  }
}

/// A filter fit and its 32 independent checks use consecutive unmixed positions.
/// The next reservation starts after all of them, including across u64 wraparound.
#[test]
fn raw_seed_reservations_advance_whole_blocks() {
  let source = Deterministic::new(u64::MAX);
  let reference = source.clone();
  for count in [33, 33, 1] {
    assert_eq!(source.reserve_seeds(count), reference.current());
    for _ in 0..count {
      reference.next_seed();
    }
    assert_eq!(source.current(), reference.current());
  }
  assert_eq!(source.next_seed(), reference.next_seed());
}

#[test]
fn automatic_reservations_give_fresh_roots() {
  assert_ne!(Unseeded.reserve_seeds(33), Unseeded.reserve_seeds(33));
}

#[test]
#[should_panic(expected = "cannot reserve an empty seed block")]
fn an_empty_reservation_would_reuse_a_root() {
  Deterministic::new(0).reserve_seeds(0);
}

#[test]
fn concurrent_reservations_cannot_split_a_block() {
  let source = Deterministic::new(0);
  let reference = source.clone();
  let mut roots = std::thread::scope(|scope| {
    let handles = (0..4)
      .map(|_| scope.spawn(|| std::array::from_fn::<_, 16, _>(|_| source.reserve_seeds(33))))
      .collect::<Vec<_>>();
    handles
      .into_iter()
      .flat_map(|h| h.join().unwrap())
      .collect::<Vec<_>>()
  });
  let mut expected = (0..roots.len())
    .map(|_| reference.reserve_seeds(33))
    .collect::<Vec<_>>();
  roots.sort_unstable();
  expected.sort_unstable();
  assert_eq!(roots, expected);
  assert_eq!(source.current(), reference.current());
}
