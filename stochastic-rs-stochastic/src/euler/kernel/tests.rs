//! CUDA renderer coverage without a device or driver compiler.

use super::cuda_language;
use super::prelude;
use super::render;

fn languages() -> Vec<(&'static str, super::Language<'static>)> {
  vec![
    ("CUDA f32", cuda_language("float")),
    ("CUDA f64", cuda_language("double")),
  ]
}

#[test]
fn every_family_renders_a_kernel_of_its_own() {
  for (name, lang) in languages() {
    for family in super::super::families::Family::ALL {
      let shape = super::Shape::new(*family, true, true);
      let source = super::render_for(&lang, shape);
      assert!(
        !source.contains("if (family =="),
        "{name}/{family:?}: a specialised kernel still compares the family"
      );
      for placeholder in [
        "STOCH_", "INDEX", "U64", "STEP", "REPORT", "LIFT", "HISTORY",
      ] {
        assert!(
          !source.contains(placeholder),
          "{name}/{family:?}: the {placeholder} placeholder survived"
        );
      }
      let balance = source.chars().fold(0i32, |d, c| match c {
        '{' => d + 1,
        '}' => d - 1,
        _ => d,
      });
      assert_eq!(balance, 0, "{name}/{family:?}: unbalanced body");
    }
  }
}

#[test]
fn a_plain_family_declares_no_scratch_it_cannot_reach() {
  let lang = cuda_language("float");
  let plain = super::Shape::new(
    super::super::families::Family::GeometricBrownian,
    false,
    false,
  );
  let source = super::render_for(&lang, plain);
  for scratch in ["lh[176]", "lj[176]", "block[512]"] {
    assert!(
      !source.contains(scratch),
      "a plain family still declares {scratch}"
    );
  }
  assert!(
    !source.contains("jump_law == 9u") && !source.contains("gi < gamma_law"),
    "a launch with no jumps still carries the jump laws"
  );
  let full = super::render_for(
    &lang,
    super::Shape::new(
      super::super::families::Family::GeometricBrownian,
      true,
      true,
    ),
  );
  assert!(
    full.len() > source.len(),
    "the jump laws must cost something, or dropping them buys nothing"
  );
}

#[test]
fn the_frame_blocks_join_into_a_balanced_body() {
  let joined = super::FRAME_BLOCKS
    .iter()
    .map(|(block, _)| *block)
    .collect::<Vec<_>>()
    .join("\n");
  let mut depth = 0i32;
  let mut lowest = 0i32;
  for c in joined.chars() {
    match c {
      '{' => depth += 1,
      '}' => depth -= 1,
      _ => {}
    }
    lowest = lowest.min(depth);
  }
  assert_eq!(
    depth, 0,
    "the frame opens and closes its own braces — the kernel's function brace \
     belongs to the language header and its close is appended by the \
     back-end — and this body is left at {depth}"
  );
  assert_eq!(
    lowest, 0,
    "a block closes a brace no earlier block opened; the order is wrong"
  );
  // Optional fragments close their braces; the required pair frames the step loop.
  for (i, (block, _)) in super::FRAME_BLOCKS.iter().enumerate() {
    let balance = block.chars().fold(0i32, |d, c| match c {
      '{' => d + 1,
      '}' => d - 1,
      _ => d,
    });
    // The two that frame the step loop, by their place in the list.
    let want = match i {
      4 => 1,
      13 => -1,
      _ => 0,
    };
    assert_eq!(
      balance, want,
      "block {i} leaves {balance} braces open, not {want}; an optional block \
       that does not close what it opens cannot be left out"
    );
  }
}

#[test]
fn every_placeholder_is_substituted() {
  for (name, lang) in languages() {
    let source = format!("{}{}", prelude(&lang), render(&lang));
    assert!(
      !source.contains("STOCH_"),
      "{name}: an intrinsic placeholder survived rendering — \
       the vocabulary names it but this Language table does not"
    );
    assert!(
      !source.contains("INDEX"),
      "{name}: the buffer-index placeholder survived rendering"
    );
    assert!(
      !source.contains("U64"),
      "{name}: the wide-integer placeholder survived rendering"
    );
  }
}

#[test]
fn every_draw_goes_through_philox_on_the_path_the_step_and_a_site() {
  for (name, lang) in languages() {
    let source = render(&lang);
    assert!(
      source.contains(
        "stoch_philox(first_path + path, i, site_noise + k, 0u, seed_lo, seed_hi, words);"
      ),
      "{name}: the noise is not one Philox call per component"
    );
    for forbidden in [
      "2654435761u",
      "1.0e-6",
      "0.999998",
      "2.3283064e-10",
      "lit(1e-7)",
      "lit(1.0e-7)",
      "0.9999999",
    ] {
      assert!(
        !source.contains(forbidden),
        "{name}: the hash RNG or a uniform clamp left {forbidden} behind"
      );
    }
    let prelude = prelude(&lang);
    let real = lang.real;
    assert!(
      prelude.contains(&format!("return e < ({real})0 ? ({real})0 : e;"))
        && !prelude.contains(&format!("return e > ({real})0 ? e : ({real})0;")),
      "{name}: an exponential from the fast log is not held at zero, or its floor drops a NaN"
    );
  }
}

#[test]
fn a_step_draws_its_uniforms_from_one_call_in_float_and_two_in_double() {
  for (name, lang) in languages() {
    assert!(
      render(&lang)
        .contains("stoch_step_uniforms(first_path + path, i, seed_lo, seed_hi, words, uniforms);"),
      "{name}: the step's uniforms are not the precision's own draw"
    );
  }
  let calls = |real| {
    prelude(&cuda_language(real))
      .matches("stoch_philox(path, step, site_uniforms, ")
      .count()
  };
  assert_eq!(
    calls("float"),
    1,
    "a float uniform is one word's top 23 bits"
  );
  assert_eq!(
    calls("double"),
    2,
    "a double uniform takes 52 bits of two calls' words"
  );
}

#[test]
fn every_intrinsic_is_named() {
  for (name, lang) in languages() {
    for (what, value) in [
      ("real", lang.real),
      ("sqrt", lang.sqrt),
      ("log", lang.log),
      ("cos", lang.cos),
      ("sin", lang.sin),
      ("exp", lang.exp),
      ("pow", lang.pow),
      ("abs", lang.abs),
      ("tanh", lang.tanh),
      ("atan", lang.atan),
      ("index", lang.index),
    ] {
      assert!(!value.is_empty(), "{name}: `{what}` has no intrinsic");
    }
  }
}

#[test]
fn every_family_reaches_the_rendered_kernel() {
  let lang = cuda_language("float");
  let body = render(&lang);
  for family in super::super::families::Family::ALL {
    let code = family.code();
    assert!(
      body.contains(&format!("family == {code}u")),
      "{family:?} (code {code}) is declared but the rendered kernel never \
       dispatches to it"
    );
  }
}

#[test]
fn live_series_draws_each_term_time_before_the_step_loop() {
  use super::super::families::Family;
  let shape = super::Shape::new(Family::StochasticVolatilityCgmy, false, false);
  for (name, lang) in languages() {
    let source = super::render_for(&lang, shape);
    let (setup, steps) = source.split_once("i < steps; i++)").expect("series step");
    assert!(setup.contains("site_series_time, j,"), "{name}");
    assert!(!steps.contains("site_series_time, j,"), "{name}");
    assert!(steps.contains("live_cell[j - 1u] == i"), "{name}");
  }
}
