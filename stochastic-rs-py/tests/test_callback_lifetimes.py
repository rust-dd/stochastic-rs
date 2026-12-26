"""A sampled process owns its callbacks and reports each strong reference to Python's GC."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

import process_cases
import stochastic_rs as sr


class Coefficient:
    def __call__(self, *args):
        return 0.02


# A repeated callback is a separate edge for every coefficient or jump law.
CALLBACK_COUNTS = {
    "Adg": 5, "Bates": 1, "BlackKarasinski": 1, "Cheyette": 2, "Cir2F": 1, "CirPlusPlus": 1,
    "CompoundCustom": 2, "CompoundPoisson": 1, "CustomJt": 1, "HestonHullWhite2F": 1,
    "HestonSlv": 1, "Hjm": 7, "HoLee": 1, "HullWhite": 1, "HullWhite2F": 1, "JumpFou": 1,
    "JumpFouCustom": 2, "Kou": 1, "LevyDiffusion": 1, "Merton": 1, "VolterraSde": 2,
}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_callbacks_participate_in_cyclic_collection(dtype, monkeypatch):
    def make_cycle(name):
        owner = Coefficient()
        with monkeypatch.context() as patch:
            for field in ("_curve", "_surface", "_jump"):
                patch.setattr(process_cases, field, owner)
            owner.model = process_cases.CASES[name](dtype)
        count = sum(ref is owner for ref in gc.get_referents(owner.model))
        assert count == CALLBACK_COUNTS[name], name
        return weakref.ref(owner)

    refs = {name: make_cycle(name) for name in CALLBACK_COUNTS}
    gc.collect()
    assert [name for name, ref in refs.items() if ref() is not None] == []


@pytest.mark.parametrize("seed", [None, 42])
def test_shared_callback_lives_until_the_last_owner_is_released(seed):
    owner = Coefficient()
    owner.model = sr.HullWhite(owner, 0.7, 0.01, 8, seed=seed)
    other = sr.HestonHullWhite2F(
        1, 0.04, 0.2, owner, 0.5, 0.01, 0.01, 0.8, np.eye(4), 9, 1, 0.04, seed=seed, scheme="qe"
    )
    ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert ref() is not None
    assert np.isfinite(other.sample_par(3)).all()
    del other
    gc.collect()
    assert ref() is None


def test_inline_callback_survives_collection_during_parallel_sampling():
    entered, resume = Event(), Event()

    def rate(t):
        entered.set()
        assert resume.wait(timeout=10)
        return 0.02

    model = sr.HullWhite(lambda t: rate(t), 0.7, 0.01, 8, seed=3)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(model.sample_par, 3)
        del model
        try:
            assert entered.wait(timeout=10)
            gc.collect()
        finally:
            resume.set()
        assert np.isfinite(future.result(timeout=10)).all()
