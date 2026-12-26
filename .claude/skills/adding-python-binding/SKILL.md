---
name: adding-python-binding
description: Add a public class or function to the stochastic_rs Python package and test the installed API.
---

# Add a Python binding

1. Select the producer and a working example from the table in `../python-bindings/SKILL.md`. Use the Rust type in the producer's Python module or its existing distribution or process macro. Keep validation and numerical work in Rust.
2. Expose one Python name without the Rust wrapper prefix. Give the class a docstring and set `module = "stochastic_rs"` and `dict`. Check the signature with `inspect.signature`, including keyword-only arguments.
3. Add the wrapper in `stochastic-rs-py/src/{distributions,stochastic,quant,copulas,stats,ai}.rs` under the correct producer. Existing groups are already loaded by `src/lib.rs`. Confirm that native results, factories and mutations round-trip through `python/stochastic_rs/_protocols.py`.
4. Add a small constructor to the matching table in `stochastic-rs-py/tests`. Exercise methods, inputs that should fail, seeded replay, array shapes and precision where relevant. Include both empty and non-contiguous data. Verify any callback preserves its Python exception.
5. Build with the AI feature, regenerate the typed package and run the installed tests from the workspace root.

```sh
maturin develop --release --locked --features ai
python stochastic-rs-py/scripts/generate_stubs.py
python stochastic-rs-py/scripts/generate_stubs.py --check
python -m pytest stochastic-rs-py/tests
python stochastic-rs-py/python_smoke.py
```

Check the changes in the generated stub, including argument and return types. Add a runnable website example and verify both languages. The website takes the export inventory from the stub.
