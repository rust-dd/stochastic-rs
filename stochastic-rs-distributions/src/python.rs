//! Python-boundary helpers for the binding crates: PyO3 raises a stopped panic as `PanicException`,
//! a `BaseException` that `except Exception` misses, so these re-raise it by cause.

pub(crate) mod law;

use std::any::Any;
use std::cell::Cell;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::sync::Once;

use pyo3::PyErr;
use pyo3::PyResult;
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyValueError;

thread_local! {
  static TRANSLATING: Cell<bool> = const { Cell::new(false) };
}

fn translate<T>(f: impl FnOnce() -> T, error: fn(String) -> PyErr) -> PyResult<T> {
  // Leave the host's panic diagnostics intact outside a translated call.
  static INSTALL: Once = Once::new();
  INSTALL.call_once(|| {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
      if !TRANSLATING.try_with(Cell::get).unwrap_or(false) {
        previous(info);
      }
    }));
  });
  let prior = TRANSLATING.replace(true);
  let result = catch_unwind(AssertUnwindSafe(f));
  TRANSLATING.set(prior);
  result.map_err(|payload| match payload.downcast::<PyErr>() {
    Ok(original) => *original,
    Err(other) => error(panic_message(other)),
  })
}

// Infallible Rust callbacks must carry the original exception back through Rayon.
pub(crate) fn callback<T>(result: PyResult<T>) -> T {
  result.unwrap_or_else(|err| std::panic::resume_unwind(Box::new(err)))
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
  payload
    .downcast_ref::<&str>()
    .map(|message| (*message).to_string())
    .or_else(|| payload.downcast_ref::<String>().cloned())
    .unwrap_or_else(|| "a Rust panic without a message".to_string())
}

/// Runs a constructor, where a panic is an assertion on an argument, and
/// reports one as a Python `ValueError` carrying the panic message.
pub fn value_error_on_panic<T>(f: impl FnOnce() -> T) -> PyResult<T> {
  translate(f, PyValueError::new_err)
}

/// Runs a sampling call, where a panic is a failure of the run — a device
/// error, an exhausted resource — and reports one as a Python `RuntimeError`.
pub fn runtime_error_on_panic<T>(f: impl FnOnce() -> T) -> PyResult<T> {
  translate(f, PyRuntimeError::new_err)
}

/// Locks a stream; call it in `Python::detach` only, so no caller waits holding the interpreter; a
/// panic caught by [`runtime_error_on_panic`] leaves the stream valid, and poison cleared.
pub fn lock_stream<T>(stream: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
  stream
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}
