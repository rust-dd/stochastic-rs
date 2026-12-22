//! Borrow structured inputs and validate a replacement before returning the updated model.

// By default the fields are the arguments of new, in order. A custom check preserves
// independent settings or reuses a validator shared with another constructor.
macro_rules! checked_inputs {
  ($($(#[$doc:meta])* $field:ident: $ty:ty => $set:ident $(as $view:ty)?),+ $(,)?) => {
    checked_inputs! {
      |p| Self::new($(p.$field),+);
      $($(#[$doc])* $field: $ty => $set $(as $view)?,)+
    }
  };
  (|$p:ident| $check:expr; $($(#[$doc:meta])* $field:ident: $ty:ty => $set:ident $(as $view:ty)?),+ $(,)?) => {
    #[track_caller]
    fn checked_update(self) -> Self {
      let $p = self;
      $check
    }

    $(
      checked_inputs!(@get $(#[$doc])* $field: $ty $(as $view)?);

      #[doc = concat!("Sets ", stringify!($field), ". Panics if the updated inputs fail the constructor checks.")]
      #[must_use]
      #[track_caller]
      pub fn $set(mut self, $field: $ty) -> Self {
        self.$field = $field;
        self.checked_update()
      }
    )+
  };
  (@get $(#[$doc:meta])* $field:ident: $ty:ty) => {
    $(#[$doc])*
    pub const fn $field(&self) -> $ty {
      self.$field
    }
  };
  (@get $(#[$doc:meta])* $field:ident: $ty:ty as $view:ty) => {
    $(#[$doc])*
    pub fn $field(&self) -> &$view {
      &self.$field
    }
  };
}
