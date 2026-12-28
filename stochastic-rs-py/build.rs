use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
  const STUB: &str = "python/stochastic_rs/__init__.pyi";
  println!("cargo:rerun-if-changed={STUB}");
  let stub = fs::read_to_string(STUB).unwrap().replace("\r\n", "\n");
  let packaged = if cfg!(feature = "ai") {
    &stub
  } else {
    stub
      .split_once("\n# Bindings: ai\n")
      .expect("the generated stub ends with the optional AI bindings")
      .0
  };
  let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
  fs::write(out.join("__init__.pyi"), packaged).unwrap();
}
