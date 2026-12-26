//! Type-erased `Fn1D` / `Fn2D` callables, the [`Expr`] coefficient language
//! and its compiled [`Program`].

use std::ops::Add;
use std::ops::Div;
use std::ops::Mul;
use std::ops::Neg;
use std::ops::Sub;

use super::float::FloatExt;
use super::grid::Grid2D;

/// `Expr::lit(0.01) + Expr::x().abs() * 0.4`: a coefficient of [`Expr::T`] and [`Expr::X`] compiled
/// to a [`Program`]; its nodes are the device engine's function table, so host and kernels agree.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Expr {
  /// The time argument.
  T,
  /// The state argument.
  X,
  /// A constant.
  Const(f64),
  /// Sum of two subexpressions.
  Add(Box<Expr>, Box<Expr>),
  /// Left operand minus the right operand.
  Sub(Box<Expr>, Box<Expr>),
  /// Product of two subexpressions.
  Mul(Box<Expr>, Box<Expr>),
  /// Left operand divided by the right operand.
  Div(Box<Expr>, Box<Expr>),
  /// `a^b`.
  Pow(Box<Expr>, Box<Expr>),
  /// Larger of the two operands.
  Max(Box<Expr>, Box<Expr>),
  /// Smaller of the two operands.
  Min(Box<Expr>, Box<Expr>),
  /// Additive inverse of the operand.
  Neg(Box<Expr>),
  /// Principal square root of the operand.
  Sqrt(Box<Expr>),
  /// Natural exponential of the operand.
  Exp(Box<Expr>),
  /// Natural logarithm of the operand.
  Ln(Box<Expr>),
  /// Absolute value of the operand.
  Abs(Box<Expr>),
  /// Hyperbolic tangent of the operand.
  Tanh(Box<Expr>),
}

impl Expr {
  /// The time argument.
  pub fn t() -> Self {
    Expr::T
  }

  /// The state argument.
  pub fn x() -> Self {
    Expr::X
  }

  /// A constant.
  pub fn lit(value: f64) -> Self {
    Expr::Const(value)
  }

  /// `√self`.
  pub fn sqrt(self) -> Self {
    Expr::Sqrt(Box::new(self))
  }

  /// `exp self`.
  pub fn exp(self) -> Self {
    Expr::Exp(Box::new(self))
  }

  /// `ln self`.
  pub fn ln(self) -> Self {
    Expr::Ln(Box::new(self))
  }

  /// `|self|`.
  pub fn abs(self) -> Self {
    Expr::Abs(Box::new(self))
  }

  /// `tanh self`.
  pub fn tanh(self) -> Self {
    Expr::Tanh(Box::new(self))
  }

  /// `self^rhs`.
  pub fn powf(self, rhs: impl Into<Expr>) -> Self {
    Expr::Pow(Box::new(self), Box::new(rhs.into()))
  }

  /// The larger of `self` and `rhs`.
  pub fn max(self, rhs: impl Into<Expr>) -> Self {
    Expr::Max(Box::new(self), Box::new(rhs.into()))
  }

  /// The smaller of `self` and `rhs`.
  pub fn min(self, rhs: impl Into<Expr>) -> Self {
    Expr::Min(Box::new(self), Box::new(rhs.into()))
  }

  /// The value at `(t, x)`, by walking the tree.
  pub fn eval<T: FloatExt>(&self, t: T, x: T) -> T {
    match self {
      Expr::T => t,
      Expr::X => x,
      Expr::Const(c) => T::from_f64_fast(*c),
      Expr::Add(a, b) => a.eval(t, x) + b.eval(t, x),
      Expr::Sub(a, b) => a.eval(t, x) - b.eval(t, x),
      Expr::Mul(a, b) => a.eval(t, x) * b.eval(t, x),
      Expr::Div(a, b) => a.eval(t, x) / b.eval(t, x),
      Expr::Pow(a, b) => a.eval(t, x).powf(b.eval(t, x)),
      Expr::Max(a, b) => a.eval(t, x).max(b.eval(t, x)),
      Expr::Min(a, b) => a.eval(t, x).min(b.eval(t, x)),
      Expr::Neg(a) => T::zero() - a.eval(t, x),
      Expr::Sqrt(a) => a.eval(t, x).sqrt(),
      Expr::Exp(a) => a.eval(t, x).exp(),
      Expr::Ln(a) => a.eval(t, x).ln(),
      Expr::Abs(a) => a.eval(t, x).abs(),
      Expr::Tanh(a) => a.eval(t, x).tanh(),
    }
  }

  /// The postfix program of this expression, or why it exceeds the kernels' bounds.
  pub fn compile(&self) -> Result<Program, ProgramError> {
    Program::compile(self)
  }

  fn emit(&self, ops: &mut Vec<(u32, f64)>, depth: &mut usize, deepest: &mut usize) {
    fn push(
      ops: &mut Vec<(u32, f64)>,
      depth: &mut usize,
      deepest: &mut usize,
      code: u32,
      value: f64,
      delta: isize,
    ) {
      ops.push((code, value));
      *depth = (*depth as isize + delta) as usize;
      *deepest = (*deepest).max(*depth);
    }
    match self {
      Expr::T => push(ops, depth, deepest, 0, 0.0, 1),
      Expr::X => push(ops, depth, deepest, 1, 0.0, 1),
      Expr::Const(c) => push(ops, depth, deepest, 2, *c, 1),
      Expr::Add(a, b)
      | Expr::Sub(a, b)
      | Expr::Mul(a, b)
      | Expr::Div(a, b)
      | Expr::Pow(a, b)
      | Expr::Max(a, b)
      | Expr::Min(a, b) => {
        a.emit(ops, depth, deepest);
        b.emit(ops, depth, deepest);
        let code = match self {
          Expr::Add(..) => 3,
          Expr::Sub(..) => 4,
          Expr::Mul(..) => 5,
          Expr::Div(..) => 6,
          Expr::Pow(..) => 7,
          Expr::Max(..) => 8,
          _ => 9,
        };
        push(ops, depth, deepest, code, 0.0, -1);
      }
      Expr::Neg(a) | Expr::Sqrt(a) | Expr::Exp(a) | Expr::Ln(a) | Expr::Abs(a) | Expr::Tanh(a) => {
        a.emit(ops, depth, deepest);
        let code = match self {
          Expr::Neg(_) => 10,
          Expr::Sqrt(_) => 11,
          Expr::Exp(_) => 12,
          Expr::Ln(_) => 13,
          Expr::Abs(_) => 14,
          _ => 15,
        };
        push(ops, depth, deepest, code, 0.0, 0);
      }
    }
  }
}

impl From<f64> for Expr {
  fn from(value: f64) -> Self {
    Expr::Const(value)
  }
}

macro_rules! expr_binary {
  ($trait:ident, $method:ident, $variant:ident) => {
    impl $trait<Expr> for Expr {
      type Output = Expr;

      fn $method(self, rhs: Expr) -> Expr {
        Expr::$variant(Box::new(self), Box::new(rhs))
      }
    }

    impl $trait<f64> for Expr {
      type Output = Expr;

      fn $method(self, rhs: f64) -> Expr {
        Expr::$variant(Box::new(self), Box::new(Expr::Const(rhs)))
      }
    }

    impl $trait<Expr> for f64 {
      type Output = Expr;

      fn $method(self, rhs: Expr) -> Expr {
        Expr::$variant(Box::new(Expr::Const(self)), Box::new(rhs))
      }
    }
  };
}

expr_binary!(Add, add, Add);
expr_binary!(Sub, sub, Sub);
expr_binary!(Mul, mul, Mul);
expr_binary!(Div, div, Div);

impl Neg for Expr {
  type Output = Expr;

  fn neg(self) -> Expr {
    Expr::Neg(Box::new(self))
  }
}

/// Why an [`Expr`] has no [`Program`]: it exceeds a bound the device kernels' fixed arrays hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProgramError {
  /// More than [`Program::MAX_OPS`] operations.
  TooLong {
    /// Number of instructions needed by the compiled expression.
    ops: usize,
  },
  /// A stack deeper than [`Program::MAX_DEPTH`].
  TooDeep {
    /// Maximum stack depth required to evaluate the expression.
    depth: usize,
  },
}

impl std::fmt::Display for ProgramError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      ProgramError::TooLong { ops } => write!(
        f,
        "an expression compiles to at most {} operations, this one needs {ops}",
        Program::MAX_OPS
      ),
      ProgramError::TooDeep { depth } => write!(
        f,
        "an expression may need a stack of at most {}, this one needs {depth}",
        Program::MAX_DEPTH
      ),
    }
  }
}

impl std::error::Error for ProgramError {}

/// A compiled [`Expr`]: at most [`Program::MAX_OPS`] ops on a stack of [`Program::MAX_DEPTH`].
/// Those are the kernels' fixed array sizes, so a program that compiles runs on every backend.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
  ops: Vec<(u32, f64)>,
  depth: usize,
}

impl Program {
  /// The most operations a program may hold.
  pub const MAX_OPS: usize = 62;
  /// The deepest stack a program may need.
  pub const MAX_DEPTH: usize = 8;

  /// The postfix program of `expr`, or the bound it exceeds.
  pub fn compile(expr: &Expr) -> Result<Self, ProgramError> {
    let mut ops = Vec::new();
    let (mut depth, mut deepest) = (0usize, 0usize);
    expr.emit(&mut ops, &mut depth, &mut deepest);
    if ops.len() > Self::MAX_OPS {
      return Err(ProgramError::TooLong { ops: ops.len() });
    }
    if deepest > Self::MAX_DEPTH {
      return Err(ProgramError::TooDeep { depth: deepest });
    }
    Ok(Self {
      ops,
      depth: deepest,
    })
  }

  /// The value at `(t, x)`, by running the code on a stack exactly as the
  /// kernels run it.
  pub fn eval<T: FloatExt>(&self, t: T, x: T) -> T {
    let mut stack = [T::zero(); Self::MAX_DEPTH];
    let mut sp = 0usize;
    for &(code, value) in &self.ops {
      match code {
        0..=2 => {
          stack[sp] = match code {
            0 => t,
            1 => x,
            _ => T::from_f64_fast(value),
          };
          sp += 1;
        }
        3..=9 => {
          let (a, b) = (stack[sp - 2], stack[sp - 1]);
          stack[sp - 2] = match code {
            3 => a + b,
            4 => a - b,
            5 => a * b,
            6 => a / b,
            7 => a.powf(b),
            8 => a.max(b),
            _ => a.min(b),
          };
          sp -= 1;
        }
        _ => {
          let a = stack[sp - 1];
          stack[sp - 1] = match code {
            10 => T::zero() - a,
            11 => a.sqrt(),
            12 => a.exp(),
            13 => a.ln(),
            14 => a.abs(),
            _ => a.tanh(),
          };
        }
      }
    }
    stack[0]
  }

  #[doc(hidden)]
  pub fn ops(&self) -> &[(u32, f64)] {
    &self.ops
  }

  /// How many operations the program holds.
  pub fn len(&self) -> usize {
    self.ops.len()
  }

  /// Whether the program holds no operation.
  pub fn is_empty(&self) -> bool {
    self.ops.is_empty()
  }

  /// The deepest stack the program needs.
  pub fn depth(&self) -> usize {
    self.depth
  }
}

/// A time-dependent scalar function evaluated on the host.
#[derive(Debug)]
#[non_exhaustive]
pub enum Fn1D<T: FloatExt> {
  /// A Rust callable evaluated on the host.
  Native(fn(T) -> T),
  #[cfg(feature = "python")]
  #[doc(hidden)]
  Py(pyo3::Py<pyo3::PyAny>),
}

/// Manual, not derived: `pyo3::Py<PyAny>` has no `Clone`, only `clone_ref(py)`, which needs a GIL
/// token, so this attaches to the interpreter the way [`Fn1D::call`]'s `Py` arm does.
impl<T: FloatExt> Clone for Fn1D<T> {
  fn clone(&self) -> Self {
    match self {
      Fn1D::Native(f) => Fn1D::Native(*f),
      #[cfg(feature = "python")]
      Fn1D::Py(callable) => Fn1D::Py(pyo3::Python::attach(|py| callable.clone_ref(py))),
    }
  }
}

impl<T: FloatExt> Fn1D<T> {
  /// Evaluates the coefficient at the supplied time.
  pub fn call(&self, t: T) -> T {
    match self {
      Fn1D::Native(f) => f(t),
      #[cfg(feature = "python")]
      Fn1D::Py(callable) => pyo3::Python::attach(|py| {
        let result: f64 = crate::python::callback(
          callable
            .call1(py, (t.to_f64().unwrap(),))
            .and_then(|v| v.extract(py)),
        );
        T::from_f64_fast(result)
      }),
    }
  }
}

impl<T: FloatExt> From<fn(T) -> T> for Fn1D<T> {
  fn from(f: fn(T) -> T) -> Self {
    Fn1D::Native(f)
  }
}

/// A time and state coefficient given by a callable, a compiled expression or a tabulated grid.
#[derive(Debug)]
#[non_exhaustive]
pub enum Fn2D<T: FloatExt> {
  /// A Rust callable evaluated on the host.
  Native(fn(T, T) -> T),
  /// A coefficient written as an [`Expr`], compiled: the one form a device
  /// kernel can evaluate.
  Expr(Program),
  /// A coefficient tabulated on a `(t, x)` grid, read by bilinear interpolation (a calibrated
  /// leverage surface, market local volatility); host only, like a closure.
  Grid(Grid2D<T>),
  #[cfg(feature = "python")]
  #[doc(hidden)]
  Py(pyo3::Py<pyo3::PyAny>),
}

/// Manual, not `#[derive(Clone)]`: see [`Fn1D`]'s own `Clone` impl doc.
impl<T: FloatExt> Clone for Fn2D<T> {
  fn clone(&self) -> Self {
    match self {
      Fn2D::Native(f) => Fn2D::Native(*f),
      Fn2D::Expr(program) => Fn2D::Expr(program.clone()),
      Fn2D::Grid(grid) => Fn2D::Grid(grid.clone()),
      #[cfg(feature = "python")]
      Fn2D::Py(callable) => Fn2D::Py(pyo3::Python::attach(|py| callable.clone_ref(py))),
    }
  }
}

impl<T: FloatExt> Fn2D<T> {
  /// Evaluates the coefficient at the given time and state.
  pub fn call(&self, t: T, u: T) -> T {
    match self {
      Fn2D::Native(f) => f(t, u),
      Fn2D::Expr(program) => program.eval(t, u),
      Fn2D::Grid(grid) => grid.eval(t, u),
      #[cfg(feature = "python")]
      Fn2D::Py(callable) => pyo3::Python::attach(|py| {
        let result: f64 = crate::python::callback(
          callable
            .call1(py, (t.to_f64().unwrap(), u.to_f64().unwrap()))
            .and_then(|v| v.extract(py)),
        );
        T::from_f64_fast(result)
      }),
    }
  }
}

impl<T: FloatExt> From<fn(T, T) -> T> for Fn2D<T> {
  fn from(f: fn(T, T) -> T) -> Self {
    Fn2D::Native(f)
  }
}

impl<T: FloatExt> TryFrom<Expr> for Fn2D<T> {
  type Error = ProgramError;

  fn try_from(expr: Expr) -> Result<Self, ProgramError> {
    Ok(Fn2D::Expr(expr.compile()?))
  }
}

impl<T: FloatExt> From<Program> for Fn2D<T> {
  fn from(program: Program) -> Self {
    Fn2D::Expr(program)
  }
}

impl<T: FloatExt> From<Grid2D<T>> for Fn2D<T> {
  fn from(grid: Grid2D<T>) -> Self {
    Fn2D::Grid(grid)
  }
}

impl<T: FloatExt> Fn2D<T> {
  /// The compiled program behind an [`Fn2D::Expr`], `None` for a closure or a
  /// Python callable — the test a device path makes before it launches.
  pub fn program(&self) -> Option<&Program> {
    match self {
      Fn2D::Expr(program) => Some(program),
      _ => None,
    }
  }
}

#[cfg(feature = "python")]
#[doc(hidden)]
pub struct CallableDist<T: FloatExt> {
  callable: pyo3::Py<pyo3::PyAny>,
  _phantom: std::marker::PhantomData<T>,
}

#[cfg(feature = "python")]
impl<T: FloatExt> CallableDist<T> {
  /// Borrow the native reference during Python's cyclic GC traversal.
  #[doc(hidden)]
  pub fn callable(&self) -> &pyo3::Py<pyo3::PyAny> {
    &self.callable
  }

  pub fn new(callable: pyo3::Py<pyo3::PyAny>) -> Self {
    Self {
      callable,
      _phantom: std::marker::PhantomData,
    }
  }
}

#[cfg(feature = "python")]
impl<T: FloatExt> rand::distr::Distribution<T> for CallableDist<T> {
  fn sample<R: rand::Rng + ?Sized>(&self, _rng: &mut R) -> T {
    pyo3::Python::attach(|py| {
      let result: f64 =
        crate::python::callback(self.callable.call0(py).and_then(|v| v.extract(py)));
      T::from_f64_fast(result)
    })
  }
}

#[cfg(test)]
mod expr_tests {
  use super::*;

  fn sample() -> Expr {
    (Expr::lit(0.01) + Expr::x().abs() * 0.4 - Expr::t() / 3.0).max(0.0) * (-Expr::x()).exp()
      + Expr::x().powf(2.0).sqrt().min(Expr::lit(1.0)).tanh()
      - Expr::lit(2.0).ln()
  }

  fn closed(t: f64, x: f64) -> f64 {
    (0.01 + x.abs() * 0.4 - t / 3.0).max(0.0) * (-x).exp() + x.powi(2).sqrt().min(1.0).tanh()
      - 2.0_f64.ln()
  }

  /// Walking the tree is the closed form.
  #[test]
  fn an_expression_evaluates_like_its_closure() {
    for (t, x) in [(0.0_f64, 0.0_f64), (0.5, -0.3), (1.0, 2.5), (0.2, 0.7)] {
      assert!((sample().eval(t, x) - closed(t, x)).abs() < 1e-12);
    }
  }

  /// The postfix program computes what the tree computes, on a stack no
  /// deeper than the kernels carry.
  #[test]
  fn a_program_runs_its_expression() {
    let program = sample().compile().unwrap();
    assert!(program.depth() <= Program::MAX_DEPTH && program.depth() >= 2);
    assert!(program.len() <= Program::MAX_OPS);
    for (t, x) in [(0.0_f64, 0.0_f64), (0.5, -0.3), (1.0, 2.5), (0.2, 0.7)] {
      let (tree, code): (f64, f64) = (sample().eval(t, x), program.eval(t, x));
      assert!((tree - code).abs() < 1e-12, "tree {tree}, program {code}");
      let single: f32 = program.eval(t as f32, x as f32);
      assert!((single as f64 - tree).abs() < 1e-5);
    }
  }

  /// A callable built from an expression runs the program.
  #[test]
  fn a_callable_from_an_expression_runs_the_program() {
    let f: Fn2D<f64> = (Expr::x() * 2.0 + Expr::t()).try_into().unwrap();
    assert!(f.program().is_some());
    assert_eq!(f.call(0.5, 1.5), 3.5);
    let g: Fn2D<f64> = Fn2D::Native(|t, x| t + x);
    assert!(g.program().is_none());
  }

  /// The bounds are exact: 62 ops and a stack of 8 compile, one op or one slot more is refused.
  #[test]
  fn a_program_longer_or_deeper_than_the_kernels_hold_is_refused() {
    let sum = |terms: usize| (0..terms).fold(Expr::x(), |acc, _| acc + Expr::t());
    let chain = |leaves: usize| (1..leaves).fold(Expr::x(), |acc, _| Expr::x() + acc);
    assert_eq!((-sum(30)).compile().map(|p| p.len()), Ok(62));
    assert_eq!(sum(31).compile(), Err(ProgramError::TooLong { ops: 63 }));
    assert_eq!(chain(8).compile().map(|p| p.depth()), Ok(8));
    assert_eq!(chain(9).compile(), Err(ProgramError::TooDeep { depth: 9 }));
    assert_eq!(
      Fn2D::<f64>::try_from(sum(31)).err(),
      Some(ProgramError::TooLong { ops: 63 })
    );
  }
}
