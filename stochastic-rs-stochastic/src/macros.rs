//! Process backend switching, device handle, precondition and Python wrapper macros.

#[macro_use]
mod backend;

#[macro_use]
mod require;

#[macro_use]
mod parameter_getters;

#[cfg(device_backend)]
#[macro_use]
mod device_handle;

#[macro_use]
mod dispatch;

#[macro_use]
mod process_methods;

#[macro_use]
mod process_1d;

#[macro_use]
mod process_2x1d;

#[macro_use]
mod process_2d;
