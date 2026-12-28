"""The typed package must describe what the installed wheel actually accepts."""

import ast
from pathlib import Path

import numpy as np
import pytest
import stochastic_rs as sr


def _declarations():
    package = Path(sr.__file__).parent
    assert (package / "py.typed").is_file()
    body = ast.parse((package / "__init__.pyi").read_text(encoding="utf-8")).body
    return {c.name: {f.name: f for f in c.body if isinstance(f, ast.FunctionDef)}
            for c in body if isinstance(c, ast.ClassDef)}


@pytest.mark.parametrize("cls,args", [
    (sr.BsmPricer, (0.2,)),
    (sr.HestonPricer, (0.04, 1.5, 0.04, 0.3, -0.7)),
    (sr.HestonFourier, (0.04, 1.5, 0.04, 0.3, -0.7)),
])
def test_query_types_match_the_installed_methods(cls, args):
    methods = _declarations()[cls.__name__]
    model = cls(*args)
    spots = np.array([100.0, 110.0])
    contract = (100.0, 0.03, 0.01, 1.0)
    for name in ("price_call", "price_put", "call_put", "price"):
        f = methods[name]
        inputs = {a.arg: ast.unparse(a.annotation) for a in f.args.args if a.arg != "self"}
        if name == "price":
            assert inputs["s"] == "ArrayLike"
            assert model.price(spots, *contract).shape == (2,)
        else:
            assert set(inputs.values()) == {"float"}
            assert ast.unparse(f.returns) == ("tuple[float, float]" if name == "call_put" else "float")
            with pytest.raises(TypeError):
                getattr(model, name)(spots, *contract)


def test_arrival_signatures_keep_ragged_components():
    declarations = _declarations()
    for name in ("CustomJt", "Hawkes", "Poisson", "MultivariateHawkes"):
        methods = declarations[name]
        single = ast.unparse(methods["sample"].returns)
        batch = ast.unparse(methods["sample_par"].returns)
        if name == "MultivariateHawkes":
            assert single == "tuple[NDArray[Any], ...]"
            assert batch == f"list[{single}]"
        else:
            assert single == "NDArray[Any]"
            assert batch == "NDArray[Any] | list[NDArray[Any]]"


@pytest.mark.parametrize("cls, args", [
    (sr.CompoundPoisson, (lambda: 0.1, 1.0)),
    (sr.CompoundCustom, (lambda: 0.1, lambda: 0.2)),
])
def test_compound_signatures_match_fixed_and_ragged_paths(cls, args):
    methods = _declarations()[cls.__name__]
    model = cls(*args, n=4, seed=3)
    sample = model.sample()
    assert isinstance(sample, tuple) and len(sample) == 3
    assert all(isinstance(row, np.ndarray) and row.shape == (5,) for row in sample)
    assert model.sample_par(2).shape == (2, len(sample), 5)
    ragged = cls(*args, t_max=0.6, seed=3).sample_par(2)
    assert isinstance(ragged, list) and len(ragged) == 2
    for path in ragged:
        assert isinstance(path, tuple) and len(path) == len(sample)
        assert all(isinstance(row, np.ndarray) and row.shape == path[0].shape for row in path)
    single = "tuple[" + ", ".join("NDArray[Any]" for _ in sample) + "]"
    assert ast.unparse(methods["sample"].returns) == single
    assert ast.unparse(methods["sample_par"].returns) == f"NDArray[Any] | list[{single}]"


def test_wheel_declares_exactly_its_exported_types_and_functions():
    path = Path(sr.__file__).with_name("__init__.pyi")
    source = Path(__file__).resolve().parents[1] / "python/stochastic_rs/__init__.pyi"
    if path.resolve() == source:
        pytest.skip("editable installs use the source stub with all optional bindings")
    body = ast.parse(path.read_text(encoding="utf-8")).body
    names = {node.name for node in body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    assert names == set(sr.__all__)


def test_diagnostics_and_optional_copula_parameters_have_concrete_types():
    declarations = _declarations()
    assert ast.unparse(declarations["HurstResult"]["hurst"].returns) == "float"
    assert ast.unparse(declarations["HurstResult"]["slope"].returns) == "float | None"
    assert ast.unparse(declarations["HestonCalibrationResult"]["iterations"].returns) == "int | None"
    assert ast.unparse(declarations["TMultivariate"]["__init__"].args.args[-1].annotation) == "float | None"
    if hasattr(sr, "HestonNn"):
        assert ast.unparse(declarations["HestonNn"]["train"].returns) == "dict[str, list[float]]"
