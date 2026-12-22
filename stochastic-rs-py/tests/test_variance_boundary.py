"""Euler variance schemes after a deterministic overshoot through zero."""

from functools import partial

import numpy as np
import pytest
import stochastic_rs as sr


def hybrid(**kwargs):
    return sr.PyHestonHullWhite2F(
        2.0, 0.125, 0.0, lambda t: 0.0, 1.0, 0.01, 0.01, 1.0, np.eye(4), 3, 1.0, 1.0, t=2.0, **kwargs
    )


def wu_zhang(**kwargs):
    return sr.PyWuZhangD([0.125], [2.0], [0.0], [0.1], [0.03], [1.0], 1, 3, t=2.0, **kwargs)


def slv(**kwargs):
    return sr.PyHestonSlv(2.0, 0.125, 0.0, 0.0, 0.0, 1.0, lambda t, s: 1.0, 3, 1.0, 1.0, t=2.0, **kwargs)


@pytest.mark.parametrize("model", [slv, hybrid, partial(hybrid, dtype="f32"), wu_zhang, partial(wu_zhang, dtype="f32")])
@pytest.mark.parametrize("seed", [None, 42])
def test_euler_boundary_controls_the_next_step(model, seed):
    for scheme, expected in [
        ("full_truncation", [1.0, 0.0, 0.0]),
        ("absorption", [1.0, 0.0, 0.25]),
        ("reflect", [1.0, 0.75, 0.5]),
    ]:
        variance = model(seed=seed, boundary=scheme).sample()[1]
        np.testing.assert_array_equal(variance, expected)
    np.testing.assert_array_equal(model(seed=seed).sample()[1], [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="boundary"):
        model(seed=seed, boundary="unknown")


def test_hybrid_qe_has_no_euler_boundary():
    with pytest.raises(ValueError, match="boundary"):
        hybrid(scheme="qe", boundary="absorption")
