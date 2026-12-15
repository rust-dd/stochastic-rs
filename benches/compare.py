"""Run one Criterion harness against two committed revisions on the same host.

    python3 benches/compare.py release/v3-rc6 copulas 'copulas/student'
    python3 benches/compare.py HEAD~1 process_generation HestonReuse --harness HEAD~1

The selected harness must compile on both revisions. Only run trusted commits.
If the paired speedups span more than 15%, repeat both orders once.
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def build(rev, bench, harness, work, name):
    source = work / name
    source.mkdir()
    with subprocess.Popen(["git", "archive", rev], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", source], stdin=archive.stdout, check=True)
    if archive.returncode:
        raise RuntimeError(f"git archive failed for {rev}")
    # Identical cases and setup on both sides, even when head introduces a benchmark.
    (source / "benches" / f"{bench}.rs").write_bytes(harness)
    cargo = os.environ.get("CARGO", "cargo")
    command = [cargo, "bench", "--locked", "--no-run", "-p", "stochastic-rs",
               "--bench", bench, "--message-format=json-render-diagnostics"]
    built = subprocess.run(command, cwd=source, check=True, stdout=subprocess.PIPE)
    for line in built.stdout.splitlines():
        obj = json.loads(line)
        if (obj["reason"] == "compiler-artifact" and obj["target"]["name"] == bench
                and obj.get("executable")):
            # Cargo may replace this path on the second build.
            return shutil.copy2(obj["executable"], work / f"{name}-bench")
    raise RuntimeError(f"missing benchmark executable for {bench}")


def measure(exe, pattern, directory):
    subprocess.run([exe, "--bench", "--noplot", pattern], check=True,
                   env={**os.environ, "CRITERION_HOME": str(directory)},
                   stdout=subprocess.DEVNULL)
    results = {}
    for file in directory.glob("**/new/estimates.json"):
        case = json.loads(file.with_name("benchmark.json").read_text())["full_id"]
        results[case] = json.loads(file.read_text())["median"]["point_estimate"]
    if not results:
        raise RuntimeError(f"no benchmarks matched {pattern!r}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("bench", choices=["copulas", "process_generation", "sampler_compare",
                                         "pricing", "fgn_fbm", "risk"])
    parser.add_argument("pattern")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--harness", help="revision supplying the benchmark source (defaults to head)")
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("use at least two pairs to alternate execution order")
    root = Path(output("git", "rev-parse", "--show-toplevel"))
    os.chdir(root)

    def commit(ref):
        return output("git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}")

    revisions = [commit(args.base), commit(args.head)]
    source = commit(args.harness) if args.harness else revisions[1]
    harness = subprocess.check_output(["git", "show", f"{source}:benches/{args.bench}.rs"])
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    print("base, head", *revisions, "harness", source)
    for key in sorted(os.environ):
        if key.startswith(("CARGO_PROFILE_BENCH_", "CARGO_PROFILE_RELEASE_")):
            print(key, os.environ[key])
    print(platform.platform(), output("rustc", "-V"))
    print("RUSTFLAGS", os.environ.get("RUSTFLAGS", ""), "Rayon threads", os.environ["RAYON_NUM_THREADS"])
    if platform.system() == "Darwin":
        print(output("sysctl", "-n", "machdep.cpu.brand_string"))
        features = output("sysctl", "hw.optional").splitlines()
        print("features", *(line.split(":")[0].removeprefix("hw.optional.") for line in features
                            if line.endswith(": 1")))
    else:
        cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        print(*(line for line in cpu.splitlines() if line.startswith(("model name", "flags", "Features"))),
              sep="\n")
    with tempfile.TemporaryDirectory(prefix="criterion-pair-") as directory:
        work = Path(directory)
        target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target"))
        os.environ["CARGO_TARGET_DIR"] = str(target.resolve())
        executables = [build(rev, args.bench, harness, work, name)
                       for rev, name in zip(revisions, ("base", "head"))]
        runs = [[], []]

        def ratios(case):
            return [a[case] / b[case] for a, b in zip(*runs)]

        pairs = args.pairs
        for pair in range(pairs + 2):
            for idx in ((0, 1) if pair % 2 == 0 else (1, 0)):
                result = measure(executables[idx], args.pattern, work / f"run-{pair}-{idx}")
                if runs[0] and runs[0][0].keys() != result.keys():
                    raise RuntimeError("benchmark set changed between runs")
                runs[idx].append(result)
            if pair + 1 == pairs:
                noisy = [case for case in runs[0][0] if max(ratios(case)) > 1.15 * min(ratios(case))]
                if not noisy:
                    break
                print("Repeating both orders due to spread in", *noisy, flush=True)
    print("pairs", len(runs[0]))
    print("case  base_ns  head_ns  paired_speedup  min..max")
    for case in sorted(runs[0][0]):
        base, head = [[r[case] for r in leg] for leg in runs]
        paired = ratios(case)
        print(f"{case}  {statistics.median(base):.1f}  {statistics.median(head):.1f}  "
              f"{statistics.median(paired):.3f}x  {min(paired):.3f}..{max(paired):.3f}")


if __name__ == "__main__":
    main()
