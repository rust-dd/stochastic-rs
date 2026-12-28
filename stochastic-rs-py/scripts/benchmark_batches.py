"""Time equally seeded CPU batches through the installed Python package."""

from argparse import ArgumentParser
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np
import stochastic_rs as sr


def compare(label, baseline, batch, clock):
    samples = ([], [])
    methods = (baseline, batch)
    for i in range(23):
        for k in (i % 2, 1 - i % 2):
            start = clock()
            methods[k]()
            elapsed = clock() - start
            if i >= 4:
                samples[k].append(elapsed / 1_000)
    first, second = map(median, samples)
    print(f"{label:<36} {first:10.2f} {second:10.2f} {first / second:7.2f}x")


def terminals(m, n, dtype, clock):
    cases = [
        (sr.Gbm, (0.03, 0.2, n, 100.0)),
        (sr.Ou, (2.0, 0.04, 0.1, n, 0.06)),
        (sr.Cir, (2.0, 0.04, 0.1, n, 0.06)),
        (sr.Heston, (2.0, 0.04, 0.4, -0.7, 0.03, n, 100.0, 0.04)),
    ]
    for cls, args in cases:
        full = cls(*args, dtype=dtype, seed=31)
        direct = cls(*args, dtype=dtype, seed=31)
        sample = (
            direct.sample_terminal_spot if cls is sr.Heston else direct.sample_terminal
        )
        index = (slice(None), 0, -1) if cls is sr.Heston else (slice(None), -1)

        def last():
            return full.sample_par(m)[index]

        np.testing.assert_array_equal(last(), sample(m))
        compare(f"{cls.__name__} {dtype} {m}x{n}", last, lambda: sample(m), clock)


def inference(cls, clock):
    model = cls(seed=7)
    lower, upper = np.array(model.param_lb), np.array(model.param_ub)
    unit = np.random.default_rng(42).uniform(size=(1_024, model.input_dim))
    params = lower + unit * (upper - lower)
    grid = np.arange(1, model.output_dim + 1)
    basis = np.sin(np.outer(np.arange(1, model.input_dim + 1), grid) * 0.11)
    surfaces = 0.2 + 0.02 * (unit - 0.5) @ basis
    model.train(params, surfaces, epochs=3, seed=5)
    for m in (1, 64, 1_024):
        rows = params[:m]

        def singles():
            return np.stack([model.predict_surface(row) for row in rows])

        np.testing.assert_allclose(
            singles(), model.predict_surfaces(rows), rtol=1e-6, atol=1e-6
        )
        compare(
            f"{cls.__name__} {m} rows",
            singles,
            lambda: model.predict_surfaces(rows),
            clock,
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-time", action="store_true", help="sum CPU time across all threads"
    )
    args = parser.parse_args()
    clock = process_time_ns if args.cpu_time else perf_counter_ns
    print("Process CPU time" if args.cpu_time else "Elapsed time")
    print(f"{'Case':<36} {'Full µs':>10} {'Direct µs':>10} {'Speedup':>8}")
    for precision in ("f32", "f64"):
        for count, points in ((64, 257), (4_096, 257), (1_024, 1_025)):
            terminals(count, points, precision, clock)
    if hasattr(sr, "HestonNn"):
        print(f"{'Case':<36} {'Singles µs':>10} {'Batch µs':>10} {'Speedup':>8}")
        for network in (sr.HestonNn, sr.OneFactorNn, sr.RBergomiNn):
            inference(network, clock)
