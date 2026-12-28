"""Configuration, value equality and pickle support for native types."""

from copy import deepcopy
from datetime import date
from functools import wraps
from inspect import signature
from math import isnan
from reprlib import Repr
from threading import RLock

_install_lock = RLock()

_short = Repr()
_short.maxother = 100

# Only these methods update configuration without exposing the changed fields.
# Samplers deliberately retain their initial seed, independent of the draw count.
_UPDATES = {
    "Calendar": ("add_holiday", "remove_holiday"),
    "ScheduleBuilder": ("frequency", "calendar", "convention", "stub", "end_of_month",
                        "forward", "backward", "imm"),
    "MultiCurve": ("add_forecast",),
}


def _copy(value):
    if value is None or isinstance(value, (str, bytes, int, float, type)) or callable(value):
        return value
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_copy(x) for x in value)
    if isinstance(value, memoryview):
        import numpy as np
        return np.array(value, copy=True)
    return deepcopy(value)


def _equal(left, right):
    if left is right:
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(x, right[k]) for k, x in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, type) or isinstance(right, type):
        return False
    if hasattr(left, "__array__") or hasattr(right, "__array__"):
        import numpy as np
        a, b = np.asarray(left), np.asarray(right)
        if a.shape != b.shape:
            return False
        if a.dtype.hasobject or b.dtype.hasobject:
            return all(_equal(x, y) for x, y in zip(a.flat, b.flat))
        numeric = a.dtype.kind in "buifc" and b.dtype.kind in "buifc"
        return np.array_equal(a, b, equal_nan=numeric)
    if isinstance(left, float) and isinstance(right, float) and isnan(left) and isnan(right):
        return True
    return left == right


def _network_files(network):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as path:
        network.save(path)
        root = Path(path)
        return (root / "metadata.txt").read_bytes(), (root / "weights.safetensors").read_bytes()


def _restore_network(cls, metadata, weights):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as path:
        root = Path(path)
        (root / "metadata.txt").write_bytes(metadata)
        (root / "weights.safetensors").write_bytes(weights)
        return cls.load(path)


def _track_training(cls):
    train = cls.train

    @wraps(train)
    def fit(self, *args, **kwargs):
        result = train(self, *args, **kwargs)
        self._trained = True
        return result

    cls.train = fit


def _restore(owner, method, args, kwargs, updates):
    factory = getattr(owner, method) if method else owner
    value = factory(*args, **kwargs)
    for name, pos, kw in updates:
        getattr(value, name)(*pos, **kw)
    return value


def _state(obj):
    cls = type(obj)
    name = cls.__name__
    if hasattr(cls, "_snapshot"):
        return cls, "_from_snapshot", obj._snapshot(), {}, ()
    if hasattr(cls, "_snapshot_fields"):
        fields = {}
        for key in cls._snapshot_fields:
            value = getattr(obj, key)
            fields[key] = value() if callable(value) else value
        return cls, "_from_snapshot", (), fields, ()
    if name == "GaussianHmm":
        return cls, "", obj._parameters(), {}, ()
    if name in {"HestonStochCorrPricer", "NelsonSiegel"}:
        return cls, "", tuple(obj._parameters()), {}, ()
    if name == "Svensson":
        return cls, "", obj.params(), {}, ()
    if name == "HestonSlvPricer":
        rates = obj.calibration_rates or (None, None)
        args = (*obj.params, obj.leverage, *rates, *obj._sampling_options())
        return cls, "", args, {}, ()
    if hasattr(obj, "set_tau"):
        fields = {}
        for key in cls.__signature__.parameters:
            getter = "theta" if key in ("lambda_", "rho") else key
            fields[key] = getattr(obj, getter)()
        return cls, "", (), fields, ()
    if name in {"GaussianMultivariate", "CVine", "DVine", "RVine",
                "NestedArchimedean", "NacNode", "LeverageSurface"}:
        fields = {k: getattr(obj, k) for k in cls.__signature__.parameters}
        return cls, "", (), fields, ()
    if "_factory" in vars(obj):
        if name in _UPDATES:
            with obj._update_lock:
                return (*obj._factory, tuple(obj._updates))
        return (*obj._factory, ())
    # Native result objects returned by a fit bypass Python __init__.
    keys = cls.__signature__.parameters
    if keys and all(hasattr(obj, k) for k in keys):
        return cls, "", (), {k: getattr(obj, k) for k in keys}, ()
    raise TypeError(f"{name} has no reconstructible configuration")


def _repr(obj):
    name = type(obj).__name__
    if getattr(obj, "_trained", False):
        return f"{name}(trained=True)"
    owner, method, args, kwargs, updates = _state(obj)
    if method and not method.startswith("_") and owner is type(obj):
        name += "." + method
    values = [_short.repr(a) for a in args]
    values.extend(f"{k}={_short.repr(v)}" for k, v in kwargs.items())
    if updates:
        values.append(f"updates={_short.repr(updates)}")
    return f"{name}({', '.join(values)})"


def _eq(obj, other):
    if type(obj) is not type(other):
        return NotImplemented
    if obj is other:
        return True
    trained = getattr(obj, "_trained", False)
    if trained != getattr(other, "_trained", False):
        return False
    if trained:
        return _network_files(obj) == _network_files(other)
    return _equal(_state(obj), _state(other))


def _reduce(obj):
    if getattr(obj, "_trained", False):
        return _restore_network, (type(obj), *_network_files(obj))
    return _restore, _state(obj)


def _parameters(sig, args, kwargs):
    bound = sig.bind(*args, **kwargs)
    for key, param in sig.parameters.items():
        if param.default is not param.empty and param.default is not Ellipsis:
            bound.arguments.setdefault(key, param.default)
    return {k: _copy(bound.arguments[k]) for k in sig.parameters if k in bound.arguments}


def _set_factory(obj, factory):
    if type(obj).__name__ in _UPDATES:
        obj._update_lock = RLock()
        obj._updates = []
    obj._factory = factory


def _initializer(cls, sig):
    def initialize(self, *args, **kwargs):
        _set_factory(self, (cls, "", (), _parameters(sig, args, kwargs)))

    return initialize


def _static(cls, method, function):
    sig = signature(function)

    @wraps(function)
    def create(*args, **kwargs):
        result = function(*args, **kwargs)
        if method == "load" and hasattr(cls, "train"):
            result._trained = True
        elif isinstance(result, cls):
            _set_factory(result, (cls, method, (), _parameters(sig, args, kwargs)))
        return result

    return staticmethod(create)


def _update_argument(value):
    saved = _copy(value)
    # The native calendar reads civil fields. Resolve date subclass properties before locking.
    if isinstance(saved, date) and type(saved) is not date:
        return date(saved.year, saved.month, saved.day)
    return saved


def _operation(cls, method, update):
    function = getattr(cls, method)
    if update:
        sig = signature(function)

        @wraps(function)
        def change(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            pos = tuple(_update_argument(v) for v in bound.args[1:])
            kw = {k: _update_argument(v) for k, v in bound.kwargs.items()}
            # Passing the snapshot also prevents a nested Calendar changing between
            # its copy and the ScheduleBuilder taking its own native clone.
            with self._update_lock:
                result = function(self, *pos, **kw)
                self._updates.append((method, pos, kw))
                return result

        return change

    @wraps(function)
    def call(self, *args, **kwargs):
        # build() consumes a ScheduleBuilder and must see a complete update.
        with self._update_lock:
            result = function(self, *args, **kwargs)
        if type(result).__module__ == "stochastic_rs":
            _set_factory(result, (self, method, _copy(args), _copy(kwargs)))
        return result

    return call


def install(native):
    with _install_lock:
        if not getattr(native, "_protocols_installed", False):
            _install(native)
            native._protocols_installed = True


def _install(native):
    for name in native.__all__:
        cls = getattr(native, name)
        if not isinstance(cls, type):
            continue
        sig = signature(cls)
        cls.__signature__ = sig
        snapshot = hasattr(cls, "_from_snapshot")
        if snapshot and not hasattr(cls, "_snapshot"):
            cls._snapshot_fields = tuple(signature(cls._from_snapshot).parameters)
        if cls.__text_signature__ is not None and not snapshot and name != "GaussianHmm":
            cls.__init__ = _initializer(cls, sig)
        if "__repr__" not in vars(cls):
            cls.__repr__ = _repr
        cls.__eq__ = _eq
        if hasattr(cls, "train") and hasattr(cls, "load"):
            _track_training(cls)
        cls.__hash__ = None
        cls.__reduce__ = _reduce
        if snapshot or name in {"NelsonSiegel", "Svensson"}:
            continue
        for key, descriptor in list(vars(cls).items()):
            if not key.startswith("_") and isinstance(descriptor, staticmethod):
                setattr(cls, key, _static(cls, key, descriptor.__func__))
        for key in _UPDATES.get(name, ()):
            setattr(cls, key, _operation(cls, key, True))
        if name == "ScheduleBuilder":
            cls.build = _operation(cls, "build", False)
