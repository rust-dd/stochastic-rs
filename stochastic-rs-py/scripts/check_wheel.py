"""Check the exact wheel tags, Python package files and installed extension."""

import argparse
import ast
from importlib.metadata import distribution
from pathlib import Path
import sys
import sysconfig
from zipfile import ZipFile


FILES = {"__init__.py", "_protocols.py", "py.typed", "__init__.pyi"}
STABLE = "cp311-abi3"
THREADED = "cp314-cp314t"


def inspect_wheels(directory, both):
    wheels = sorted(directory.glob("stochastic_rs-*.whl"))
    tags = []
    for path in wheels:
        tags.append("-".join(path.name.split("-")[-3:-1]))
        with ZipFile(path) as wheel:
            files = {f.removeprefix("stochastic_rs/") for f in wheel.namelist()
                     if f.startswith("stochastic_rs/")}
            if missing := FILES - files:
                raise RuntimeError(f"{path.name} missing {sorted(missing)}")
            if sum(f.startswith("_native.") and f.endswith((".so", ".pyd")) for f in files) != 1:
                raise RuntimeError(f"{path.name} must contain exactly one native module")
    if both:
        expected = [STABLE, THREADED]
    elif sysconfig.get_config_var("Py_GIL_DISABLED"):
        expected = [THREADED]
    elif sys.version_info[:2] == (3, 11) or tags == [STABLE]:
        expected = [STABLE]
    else:
        version = f"cp{sys.version_info.major}{sys.version_info.minor}"
        expected = [f"{version}-{version}"]
    if sorted(tags) != sorted(expected):
        raise RuntimeError(f"expected {expected}, found {tags}")
    print("Wheel tags", tags)


def check_import():
    threaded = sysconfig.get_config_var("Py_GIL_DISABLED")
    import stochastic_rs as sr
    import numpy as np

    if threaded and sys._is_gil_enabled():
        raise RuntimeError("free-threaded import enabled the GIL")
    dist = distribution("stochastic-rs")
    package = Path(dist.locate_file("stochastic_rs")).resolve()
    for module in (sr, sr._native):
        if Path(module.__file__).resolve().parent != package:
            raise RuntimeError(f"unexpected module path {module.__file__}")
    assert sr.__version__ == dist.version
    stub = ast.parse((package / "__init__.pyi").read_text(encoding="utf-8"))
    names = {node.name for node in stub.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    if names != set(sr.__all__):
        raise RuntimeError(f"stub and native exports differ: {sorted(names ^ set(sr.__all__))}")
    model = sr.Gbm(0.05, 0.2, 16, x0=1.0, seed=1)
    assert np.isfinite(model.sample()).all()
    print(sr.__version__, sr._native.__file__, len(sr.__all__), "free-threaded", bool(threaded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--installed", action="store_true")
    args = parser.parse_args()
    inspect_wheels(args.directory, args.both)
    if args.installed:
        check_import()
