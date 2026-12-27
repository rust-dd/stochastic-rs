//! Sobol points by Gray code on Joe and Kuo's `new-joe-kuo-6.21201` table (21201 dimensions);
//! Matoušek's scramble and shift in [`SobolSeq::scrambled`] give randomised-QMC error bars.
//!
//! $$
//! x_n = \bigoplus_{k:\\,b_k(n)=1} v_k,\quad
//! n = \sum_k b_k(n)\\,2^k
//! $$
//!
//! Reference: Joe, Kuo (2008), SIAM J. Sci. Comput. 30(5), 2635-2654, DOI 10.1137/070709359.
//! Reference: Antonov, Saleev (1979), 19(1), 252-256, DOI 10.1016/0041-5553(79)90085-5.
//! Reference: Owen, A.B. (1998), J. Complex. 14(4), 466-489, DOI 10.1006/jcom.1998.0487.
//! Reference: Matoušek, J. (1998), J. Complex. 14(4), 527-556, DOI 10.1006/jcom.1998.0489.

use std::sync::OnceLock;

use ndarray::Array2;
use rand::Rng;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::SimdRng;

use crate::traits::FloatExt;

const BITS: usize = 32;

/// Joe and Kuo's `new-joe-kuo-6.21201`: `d s a m_1 … m_s` per line.
const JOE_KUO_TABLE: &str = include_str!("joe_kuo_6_21201.txt");

/// Highest dimension the embedded table covers.
pub const MAX_DIMENSIONS: usize = 21_201;

/// The table below its header line.
const ROWS: &str = {
  let bytes = JOE_KUO_TABLE.as_bytes();
  let mut header = 0;
  while bytes[header] != b'\n' {
    header += 1;
  }
  match std::str::from_utf8(bytes.split_at(header + 1).1) {
    Ok(rows) => rows,
    Err(_) => panic!("Joe-Kuo table: a header that ends inside a character"),
  }
};

/// Primitive-polynomial data of one dimension: degree `s`, the middle coefficients `a`, and the
/// `s` initial direction numbers, the first `s` of `m`.
struct Polynomial {
  s: u32,
  a: u32,
  m: [u32; BITS],
}

impl Polynomial {
  fn parse(line: &str, d: usize) -> Self {
    let mut fields = line.split_whitespace().map(|v| v.parse::<u32>().ok());
    let mut field = |name: &str| {
      let value = fields.next().flatten();
      value.unwrap_or_else(|| panic!("Joe-Kuo table: no {name} where dimension {d} belongs"))
    };
    assert_eq!(
      field("d") as usize,
      d,
      "Joe-Kuo table: dimensions must be consecutive"
    );
    let (s, a) = (field("s"), field("a"));
    let (mut m, mut count) = ([0; BITS], 0);
    for value in fields {
      assert!(
        count < BITS,
        "Joe-Kuo table: dimension {d} has over {BITS} m_i"
      );
      m[count] = value.expect("Joe-Kuo table: m_i");
      count += 1;
    }
    assert_eq!(
      count, s as usize,
      "Joe-Kuo table: dimension {d} carries {count} of {s} m_i"
    );
    Self { s, a, m }
  }

  fn direction_numbers(&self) -> [u32; BITS] {
    compute_direction_numbers(self.s, self.a, &self.m[..self.s as usize])
  }
}

/// One row of the table, read when first reached: its direction numbers, the text below it and
/// the row below, so that a sequence in `d` dimensions parses `d - 1` lines and not the table.
struct Row {
  numbers: [u32; BITS],
  below: &'static str,
  next: OnceLock<Box<Row>>,
}

impl Row {
  /// The row of dimension `d`, the first line of `text`.
  fn parse(text: &'static str, d: usize) -> Box<Self> {
    let (line, below) = text.split_once('\n').unwrap_or((text, ""));
    Box::new(Self {
      numbers: Polynomial::parse(line, d).direction_numbers(),
      below,
      next: OnceLock::new(),
    })
  }
}

/// The table's first row, of dimension 2: the head of the rows read so far.
static TABLE: OnceLock<Box<Row>> = OnceLock::new();

/// The rows of `text` under `head` from dimension 2 on, each parsed as it is first reached.
fn rows(
  head: &'static OnceLock<Box<Row>>,
  mut text: &'static str,
) -> impl Iterator<Item = &'static Row> {
  let (mut cell, mut d) = (head, 1);
  std::iter::from_fn(move || {
    d += 1;
    let row = cell.get_or_init(|| Row::parse(text, d));
    (cell, text) = (&row.next, row.below);
    Some(&**row)
  })
}

/// Compute 32-bit direction numbers from the primitive polynomial data.
fn compute_direction_numbers(s: u32, a: u32, m_init: &[u32]) -> [u32; BITS] {
  let s = s as usize;
  let mut v = [0u32; BITS];

  for j in 0..s {
    v[j] = m_init[j] << (BITS - 1 - j);
  }

  for j in s..BITS {
    let mut val = v[j - s] ^ (v[j - s] >> s as u32);
    for k in 1..s {
      let c_k = (a >> (s as u32 - 1 - k as u32)) & 1;
      if c_k == 1 {
        val ^= v[j - k];
      }
    }
    v[j] = val;
  }

  v
}

/// Direction numbers of the van der Corput first dimension.
fn first_dimension() -> [u32; BITS] {
  let mut v0 = [0u32; BITS];
  for (j, v) in v0.iter_mut().enumerate() {
    *v = 1u32 << (BITS - 1 - j);
  }
  v0
}

/// Matoušek's random linear scramble of one dimension: each direction number `v`, a column of the
/// generating matrix, maps to `L v` over GF(2), `L` random unit lower-triangular.
fn linear_scramble(direction: &mut [u32; BITS], rng: &mut SimdRng) {
  let mut rows = [0u32; BITS];
  for (i, row) in rows.iter_mut().enumerate() {
    // Row `i` of `L`: the diagonal at bit `BITS − 1 − i`, random bits above it, zeros below.
    let diagonal = 1u32 << (BITS - 1 - i);
    let free_mask = if i == 0 { 0 } else { !0u32 << (BITS - i) };
    *row = (rng.next_u32() & free_mask) | diagonal;
  }
  for v in direction.iter_mut() {
    let mut scrambled = 0u32;
    for (i, row) in rows.iter().enumerate() {
      if !(row & *v).count_ones().is_multiple_of(2) {
        scrambled |= 1u32 << (BITS - 1 - i);
      }
    }
    *v = scrambled;
  }
}

/// Sobol low-discrepancy sequence generator.
#[derive(Debug, Clone)]
pub struct SobolSeq {
  n_dims: usize,
  // A Gray-code step reads one contiguous row across dimensions.
  direction: Vec<u32>,
  shift: Vec<u32>,
}

impl SobolSeq {
  /// Unscrambled Sobol generator for `n_dims` dimensions;
  /// panics unless `0 < n_dims <= MAX_DIMENSIONS`.
  pub fn new(n_dims: usize) -> Self {
    Self::build(n_dims, || None)
  }

  /// Owen-type scrambled Sobol generator (random linear scramble plus digital shift), reproducible
  /// for a `Deterministic` seed. Panics unless `0 < n_dims <= MAX_DIMENSIONS`.
  pub fn scrambled<S: SeedExt>(n_dims: usize, seed: &S) -> Self {
    Self::build(n_dims, || Some(SimdRng::from_seed(seed.next_seed())))
  }

  fn build(n_dims: usize, rng: impl FnOnce() -> Option<SimdRng>) -> Self {
    assert!(
      n_dims > 0 && n_dims <= MAX_DIMENSIONS,
      "n_dims must satisfy `0 < n_dims <= {MAX_DIMENSIONS}`, got n_dims = {n_dims}"
    );
    let mut rng = rng();
    let mut direction = vec![0; n_dims * BITS];
    let mut shift = vec![0; n_dims];
    let numbers = std::iter::once(first_dimension())
      .chain(rows(&TABLE, ROWS).take(n_dims - 1).map(|row| row.numbers));
    for (j, mut v) in numbers.enumerate() {
      if let Some(rng) = &mut rng {
        linear_scramble(&mut v, rng);
        shift[j] = rng.next_u32();
      }
      for (row, value) in direction.chunks_exact_mut(n_dims).zip(v) {
        row[j] = value;
      }
    }
    Self {
      n_dims,
      direction,
      shift,
    }
  }

  /// Whether the generator carries a scramble.
  pub fn is_scrambled(&self) -> bool {
    self.shift.iter().any(|s| *s != 0)
  }

  /// Generate `n_points` Sobol points in `[0, 1)^d` (Gray-code order).
  ///
  /// Returns an `(n_points, n_dims)` array.
  pub fn sample<T: FloatExt>(&self, n_points: usize) -> Array2<T> {
    let mut out = Array2::<T>::zeros((n_points, self.n_dims));
    self.fill_from(0, out.as_slice_mut().expect("contiguous output"));
    out
  }

  /// Fill whole row-major points after skipping `offset` points of [`Self::sample`].
  /// Panics on partial rows or index overflow. The 32-bit net repeats every 2³² points.
  pub fn fill_from<T: FloatExt>(&self, offset: usize, out: &mut [T]) {
    const BLOCK: usize = 64;
    let d = self.n_dims;
    super::check_block(offset, out.len(), d);
    if out.is_empty() {
      return;
    }
    let scale = T::from_f64_fast(1.0 / (1u64 << BITS) as f64);
    for (tile, shift) in self.shift.chunks(BLOCK).enumerate() {
      let start = tile * BLOCK;
      let end = start + shift.len();
      let mut state = [0u32; BLOCK];
      let x = &mut state[..shift.len()];
      x.copy_from_slice(shift);

      // Recover the state just before this block directly from the Gray code of the skipped point.
      let mut gray = offset as u32 ^ ((offset as u32) >> 1);
      while gray != 0 {
        let base = gray.trailing_zeros() as usize * d;
        for (v, &dir) in x.iter_mut().zip(&self.direction[base + start..base + end]) {
          *v ^= dir;
        }
        gray &= gray - 1;
      }
      for (i, row) in out.chunks_exact_mut(d).enumerate() {
        let bit = ((offset + i + 1) as u32).trailing_zeros() as usize;
        let base = bit.min(BITS - 1) * d;
        let dirs = &self.direction[base + start..base + end];
        let dest = &mut row[start..end];
        for j in 0..x.len() {
          x[j] ^= dirs[j];
          dest[j] = super::half_open(T::from_f64_fast(x[j] as f64) * scale);
        }
      }
    }
  }

  /// Number of coordinates returned for each point of the sequence.
  pub fn n_dims(&self) -> usize {
    self.n_dims
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  #[test]
  fn sobol_dim1_first_points() {
    let seq = SobolSeq::new(1);
    let pts: Array2<f64> = seq.sample(3);
    // Gray-code order: 0.5, 0.75, 0.25
    assert!((pts[[0, 0]] - 0.5).abs() < 1e-10);
    assert!((pts[[1, 0]] - 0.75).abs() < 1e-10);
    assert!((pts[[2, 0]] - 0.25).abs() < 1e-10);
  }

  #[test]
  fn sobol_points_in_unit_cube() {
    let seq = SobolSeq::new(10);
    let pts: Array2<f64> = seq.sample(1000);
    for i in 0..1000 {
      for j in 0..10 {
        assert!(pts[[i, j]] >= 0.0 && pts[[i, j]] < 1.0);
      }
    }
  }

  #[test]
  fn sobol_mean_converges_to_half() {
    let seq = SobolSeq::new(3);
    let n = 1023; // 2^10 − 1 for best uniformity
    let pts: Array2<f64> = seq.sample(n);
    for j in 0..3 {
      let mean: f64 = (0..n).map(|i| pts[[i, j]]).sum::<f64>() / n as f64;
      assert!(
        (mean - 0.5).abs() < 0.02,
        "dim {j} mean = {mean:.4}, expected ≈ 0.5"
      );
    }
  }

  /// A line parses to the file's numbers: dimension 3 is `x² + x + 1` with `m = (1, 3)`, the
  /// last a degree-18 polynomial with its 18 initial numbers.
  #[test]
  fn a_parsed_line_matches_the_joe_kuo_file() {
    let parsed = |d: usize| {
      let line = ROWS.lines().nth(d - 2).unwrap();
      let p = Polynomial::parse(line, d);
      (p.s, p.a, p.m[..p.s as usize].to_vec())
    };
    assert_eq!(parsed(2), (1, 0, vec![1]));
    assert_eq!(parsed(3), (2, 1, vec![1, 3]));
    assert_eq!(parsed(4), (3, 1, vec![1, 3, 1]));
    assert_eq!(
      parsed(MAX_DIMENSIONS),
      (
        18,
        131_059,
        vec![
          1, 1, 7, 11, 15, 7, 37, 239, 337, 245, 1557, 3681, 7357, 9639, 27367, 26869, 114_603,
          86_317
        ]
      )
    );
  }

  /// Reads that each go further down one table, the last to its end, give the numbers of a parse
  /// of every line, and none parses a line below the last row it was asked for.
  #[test]
  fn rows_read_on_demand_are_those_of_a_full_parse() {
    let numbers = |(row, line): (usize, &str)| {
      let fields = line.split_whitespace().map(|v| v.parse::<u32>().unwrap());
      let fields = fields.collect::<Vec<_>>();
      assert_eq!(fields[0] as usize, row + 2);
      compute_direction_numbers(fields[1], fields[2], &fields[3..])
    };
    let full = JOE_KUO_TABLE.lines().skip(1).enumerate().map(numbers);
    let full = full.collect::<Vec<_>>();
    assert_eq!(full.len(), MAX_DIMENSIONS - 1);
    let table = Box::leak(Box::<OnceLock<Box<Row>>>::default());
    for asked in [1, 4, MAX_DIMENSIONS - 1] {
      let read = rows(table, ROWS).take(asked).collect::<Vec<_>>();
      assert!(read.iter().map(|row| &row.numbers).eq(&full[..asked]));
      let last = read[asked - 1];
      assert!(last.next.get().is_none());
      assert_eq!(last.below.is_empty(), asked == MAX_DIMENSIONS - 1);
    }
  }

  /// `scipy.stats.qmc.Sobol(d, scramble=False).random_base2(4)`, the same table in the same
  /// Gray-code order from the origin: output `i` is scipy's point `i + 1`.
  #[test]
  fn matches_scipy_across_the_table() {
    let cases: [(usize, usize, [f64; 15]); 7] = [
      (
        3,
        0,
        [
          0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125, 0.1875, 0.6875, 0.9375, 0.4375, 0.3125,
          0.8125, 0.5625, 0.0625,
        ],
      ),
      (
        3,
        1,
        [
          0.5, 0.25, 0.75, 0.375, 0.875, 0.125, 0.625, 0.3125, 0.8125, 0.0625, 0.5625, 0.1875,
          0.6875, 0.4375, 0.9375,
        ],
      ),
      (
        3,
        2,
        [
          0.5, 0.25, 0.75, 0.625, 0.125, 0.875, 0.375, 0.9375, 0.4375, 0.6875, 0.1875, 0.3125,
          0.8125, 0.0625, 0.5625,
        ],
      ),
      (
        21,
        20,
        [
          0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.1875, 0.6875, 0.4375, 0.9375, 0.0625,
          0.5625, 0.3125, 0.8125,
        ],
      ),
      (
        22,
        21,
        [
          0.5, 0.75, 0.25, 0.125, 0.625, 0.875, 0.375, 0.6875, 0.1875, 0.4375, 0.9375, 0.5625,
          0.0625, 0.3125, 0.8125,
        ],
      ),
      (
        1000,
        999,
        [
          0.5, 0.75, 0.25, 0.125, 0.625, 0.875, 0.375, 0.9375, 0.4375, 0.1875, 0.6875, 0.8125,
          0.3125, 0.0625, 0.5625,
        ],
      ),
      (
        21201,
        21200,
        [
          0.5, 0.75, 0.25, 0.625, 0.125, 0.375, 0.875, 0.3125, 0.8125, 0.5625, 0.0625, 0.9375,
          0.4375, 0.1875, 0.6875,
        ],
      ),
    ];
    for (d, col, want) in cases {
      let pts: Array2<f64> = SobolSeq::new(d).sample(15);
      for (i, w) in want.into_iter().enumerate() {
        assert_eq!(pts[[i, col]], w, "d={d} col={col} point {i}");
      }
    }
    // 4095 points of the last and of a mid-table dimension, as index-weighted
    // checksums of the same scipy run.
    let pts: Array2<f64> = SobolSeq::new(21201).sample(4095);
    let checksum = |col: usize| {
      (0..4095)
        .map(|i| (i + 1) as f64 * pts[[i, col]])
        .sum::<f64>()
    };
    assert_eq!(checksum(21200), 4_192_768.25);
    assert_eq!(checksum(4999), 4_193_280.25);
  }

  /// A scrambled net keeps its stratification: the first `2^m − 1` outputs, from index 1, hit
  /// `2^m − 1` distinct dyadic intervals of width `2^{−m}` per coordinate, one left empty.
  #[test]
  fn scramble_preserves_the_net_property() {
    let m = 10;
    let n = (1usize << m) - 1;
    let seq = SobolSeq::scrambled(8, &Deterministic::new(42));
    assert!(seq.is_scrambled());
    let pts: Array2<f64> = seq.sample(n);
    for j in 0..8 {
      let mut hits = vec![0usize; n + 1];
      for i in 0..n {
        let x = pts[[i, j]];
        assert!((0.0..1.0).contains(&x));
        hits[(x * (n + 1) as f64) as usize] += 1;
      }
      assert!(
        hits.iter().all(|h| *h <= 1),
        "dim {j}: an interval is hit twice"
      );
      assert_eq!(
        hits.iter().filter(|h| **h == 0).count(),
        1,
        "dim {j}: empty intervals"
      );
    }
  }

  /// Scrambling is reproducible per seed, differs across seeds, and stays
  /// unbiased.
  #[test]
  fn scramble_is_seeded_and_unbiased() {
    let a: Array2<f64> = SobolSeq::scrambled(5, &Deterministic::new(7)).sample(64);
    let b: Array2<f64> = SobolSeq::scrambled(5, &Deterministic::new(7)).sample(64);
    let c: Array2<f64> = SobolSeq::scrambled(5, &Deterministic::new(8)).sample(64);
    assert_eq!(a, b);
    assert_ne!(a, c);
    let plain: Array2<f64> = SobolSeq::new(5).sample(64);
    assert_ne!(a, plain);
    let pts: Array2<f64> = SobolSeq::scrambled(5, &Deterministic::new(9)).sample(4096);
    for j in 0..5 {
      let mean: f64 = (0..4096).map(|i| pts[[i, j]]).sum::<f64>() / 4096.0;
      assert!((mean - 0.5).abs() < 0.01, "dim {j} mean = {mean}");
    }
  }

  /// Golden bits: a seeded design must replay across releases; table, order or scramble drift fails
  /// here.
  #[test]
  fn a_scrambled_column_is_pinned_bit_for_bit() {
    let pts = SobolSeq::scrambled(8, &Deterministic::new(7)).sample::<f64>(3);
    let got = (0..3)
      .map(|i| format!("{:016x}", pts[[i, 7]].to_bits()))
      .collect::<Vec<_>>();
    assert_eq!(
      got,
      ["3fa6b0adb6000000", "3fdae79592800000", "3fecb1894e600000"]
    );
  }

  #[test]
  #[should_panic(expected = "n_dims must satisfy `0 < n_dims <= 21201`, got n_dims = 21202")]
  fn rejects_dimensions_beyond_the_table() {
    let _ = SobolSeq::new(MAX_DIMENSIONS + 1);
  }

  #[test]
  #[should_panic(expected = "n_dims must satisfy `0 < n_dims <= 21201`, got n_dims = 0")]
  fn rejects_zero_dimensions() {
    let _ = SobolSeq::new(0);
  }
}

#[cfg(feature = "python")]
/// Generate a Sobol low-discrepancy sequence with optional seeded scrambling.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "SobolSeq", module = "stochastic_rs", dict)]
pub struct PySobolSeq {
  inner: SobolSeq,
}

#[cfg(feature = "python")]
#[pyo3::prelude::pymethods]
impl PySobolSeq {
  /// Sobol sequence in `n_dims` dimensions (up to 21201); a `seed` switches
  /// on the Owen-type scramble.
  #[new]
  #[pyo3(signature = (n_dims, seed=None))]
  fn new(n_dims: usize, seed: Option<u64>) -> pyo3::PyResult<Self> {
    crate::python::value_error_on_panic(|| {
      let inner = match seed {
        Some(s) => {
          SobolSeq::scrambled(n_dims, &stochastic_rs_core::simd_rng::Deterministic::new(s))
        }
        None => SobolSeq::new(n_dims),
      };
      Self { inner }
    })
  }

  /// `(n_points, n_dims)` array of points in `[0, 1)`.
  fn sample<'py>(
    &self,
    py: pyo3::Python<'py>,
    n_points: usize,
  ) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray2<f64>>> {
    crate::python::runtime_error_on_panic(|| {
      use numpy::IntoPyArray;
      py.detach(|| self.inner.sample::<f64>(n_points))
        .into_pyarray(py)
    })
  }

  #[getter]
  fn n_dims(&self) -> usize {
    self.inner.n_dims()
  }

  #[getter]
  fn is_scrambled(&self) -> bool {
    self.inner.is_scrambled()
  }
}
