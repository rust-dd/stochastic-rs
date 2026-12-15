use rand::Rng;

use super::SimdRng;

fn check_mixed_fills<T: Copy + PartialEq + std::fmt::Debug>(
  lanes: usize,
  next: fn(&mut SimdRng) -> T,
  fill: fn(&mut SimdRng, &mut [T]),
  guard: T,
) {
  let mut reference = SimdRng::from_seed(73);
  let draws: [T; 128] = std::array::from_fn(|_| next(&mut reference));
  for prefix in [0usize, 1, 7, 8, 9] {
    for len in 0usize..=65 {
      for offset in [1, 2, 3] {
        let mut rng = SimdRng::from_seed(73);
        for &expected in &draws[..prefix] {
          assert_eq!(next(&mut rng), expected);
        }

        // A scalar refill reserves eight draws. A bulk tail consumes an entire engine vector.
        let start = prefix.next_multiple_of(8);
        let end = start + len.next_multiple_of(lanes);
        let mut out = [guard; 69];
        fill(&mut rng, &mut out[offset..offset + len]);
        assert_eq!(&out[offset..offset + len], &draws[start..start + len]);
        assert!(
          out[..offset]
            .iter()
            .chain(&out[offset + len..])
            .all(|&x| x == guard)
        );

        // The scalar cache still holds the unused prefix, then refills past the bulk tail.
        for &expected in draws[prefix..start].iter().chain(&draws[end..end + 9]) {
          assert_eq!(
            next(&mut rng),
            expected,
            "prefix={prefix}, len={len}, offset={offset}"
          );
        }
      }
    }
  }
}

#[test]
fn mixed_uniform_fills_preserve_buffered_draws_and_skip_unused_lanes() {
  check_mixed_fills(4, SimdRng::next_f64, SimdRng::fill_uniform_f64, -1.0);
  check_mixed_fills(8, SimdRng::next_f32, SimdRng::fill_uniform_f32, -1.0);
}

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
