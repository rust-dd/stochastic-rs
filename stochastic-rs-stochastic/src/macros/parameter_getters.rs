//! Read-only access to model inputs. Only the model's setters may rebuild derived state.

macro_rules! parameter_getters {
  () => {};
  ($(#[$doc:meta])* $name:ident: &$ty:ty, $($rest:tt)*) => {
    $(#[$doc])*
    pub fn $name(&self) -> &$ty {
      &self.$name
    }

    parameter_getters! { $($rest)* }
  };
  ($(#[$doc:meta])* $name:ident: $ty:ty, $($rest:tt)*) => {
    $(#[$doc])*
    pub fn $name(&self) -> $ty {
      self.$name
    }

    parameter_getters! { $($rest)* }
  };
}
