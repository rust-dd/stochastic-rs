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
    for name in ("CustomJt", "Hawkes", "Poisson", "CompoundCustom", "CompoundPoisson", "MultivariateHawkes"):
        methods = declarations[name]
        single = ast.unparse(methods["sample"].returns)
        batch = ast.unparse(methods["sample_par"].returns)
        if name == "MultivariateHawkes":
            assert single == "tuple[NDArray[Any], ...]"
            assert batch == f"list[{single}]"
        elif name.startswith("Compound"):
            assert single == "tuple[NDArray[Any], NDArray[Any]]"
            assert batch == f"NDArray[Any] | list[{single}]"
        else:
            assert single == "NDArray[Any]"
            assert batch == "NDArray[Any] | list[NDArray[Any]]"
