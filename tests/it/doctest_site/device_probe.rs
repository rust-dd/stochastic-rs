// docs: concepts/backends#probing-a-device-and-handling-its-failures
#![cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]

use stochastic_rs::stochastic::device::Metal;
use stochastic_rs::traits::Backend;

#[test]
fn probe_the_default_metal_device() {
  match Metal::default().probe() {
    Ok(info) => println!("{} on {} ({:?})", info.backend, info.name, info.precisions),
    Err(error) => eprintln!("{error}"),
  }
}
