"""Run one Criterion harness against two committed revisions on the same host.

    python3 benches/compare.py release/v3-rc6 copulas 'copulas/student'
    python3 benches/compare.py HEAD~1 process_generation HestonReuse --harness HEAD~1
    python3 benches/compare.py HEAD~1 calibration rbergomi --output paired.json
    python3 benches/compare.py HEAD~1 fgn_accelerate FGN --features accelerate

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
import sys
import tempfile
from pathlib import Path


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def harness_files(rev, bench):
    files = output("git", "ls-tree", "-r", "--name-only", rev, "--", "benches").splitlines()
    targets = {Path(f).stem for f in files if Path(f).match("benches/*.rs")}
    targets.update(Path(f).parent.name for f in files if Path(f).match("benches/*/main.rs"))
    if bench not in targets:
        raise ValueError(f"unknown benchmark {bench!r}, choose from {', '.join(sorted(targets))}")
    selected = [
        f for f in files
        if f == f"benches/{bench}.rs" or f.startswith((f"benches/{bench}/", "benches/common/"))
    ]

    def read(path):
        return subprocess.check_output(["git", "show", f"{rev}:{path}"])

    harness = {f: read(f) for f in selected}
    # The calibration harness includes this module via #[path] outside benches/.
    fixture = "tests/common/lm_calibration.rs"
    if fixture.encode() in harness.get("benches/calibration.rs", b""):
        harness[fixture] = read(fixture)
    return harness


def build(rev, bench, harness, work, name, flags, target):
    source = work / name
    source.mkdir()
    with subprocess.Popen(["git", "archive", rev], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", source], stdin=archive.stdout, check=True)
    if archive.returncode:
        raise RuntimeError(f"git archive failed for {rev}")
    # Identical cases and setup on both sides, even when head introduces a benchmark.
    for relative, content in harness.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    cargo = os.environ.get("CARGO", "cargo")
    command = [cargo, "bench", "--locked", "--no-run", "-p", "stochastic-rs",
               "--bench", bench, *flags, "--target-dir", str(target / name),
               "--message-format=json-render-diagnostics"]
    built = subprocess.run(command, cwd=source, check=True, stdout=subprocess.PIPE)
    for line in built.stdout.splitlines():
        obj = json.loads(line)
        if (obj["reason"] == "compiler-artifact" and obj["target"]["name"] == bench
                and obj.get("executable")):
            return shutil.copy2(obj["executable"], work / f"{name}-bench")
    raise RuntimeError(f"missing benchmark executable for {bench}")


def measure(exe, pattern, directory, quick):
    options = ["--quick"] if quick else []
    command = [exe, "--bench", "--noplot", *options, pattern]
    devices = set()
    with subprocess.Popen(command, env={**os.environ, "CRITERION_HOME": str(directory)},
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as proc:
        for line in proc.stderr:
            sys.stderr.write(line)
            if line.startswith("BENCH_BACKEND "):
                devices.add(line.removeprefix("BENCH_BACKEND ").strip())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    results = {}
    for file in directory.glob("**/new/estimates.json"):
        metadata = json.loads(file.with_name("benchmark.json").read_text())
        case = metadata["full_id"]
        if case in results:
            raise RuntimeError(f"duplicate Criterion case {case!r}")
        results[case] = {
            "throughput": metadata.get("throughput"),
            "median_ns": json.loads(file.read_text())["median"]["point_estimate"],
            "sample": json.loads(file.with_name("sample.json").read_text()),
        }
    if not results:
        raise RuntimeError(f"no benchmarks matched {pattern!r}")
    return results, sorted(devices)


def host_info():
    if platform.system() == "Darwin":
        features = output("sysctl", "hw.optional").splitlines()
        cpu = [output("sysctl", "-n", "machdep.cpu.brand_string"),
               *(line.split(":")[0].removeprefix("hw.optional.") for line in features
                 if line.endswith(": 1"))]
    elif Path("/proc/cpuinfo").exists():
        info = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        cpu = [line for line in info.splitlines() if line.startswith(("model name", "flags", "Features"))]
    else:
        cpu = [platform.processor()]
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("CARGO_PROFILE_BENCH_", "CARGO_PROFILE_RELEASE_"))
           or k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RAYON_NUM_THREADS")}
    return {"platform": platform.platform(), "rustc": output("rustc", "-vV"), "cpu": cpu, "env": env}


def paired_runs(executables, work, pattern, pairs, quick):
    runs = [[], []]
    devices = None
    for pair in range(pairs + 2):
        for idx in ((0, 1) if pair % 2 == 0 else (1, 0)):
            result, current = measure(executables[idx], pattern, work / f"run-{pair}-{idx}", quick)
            if devices is None:
                devices = current
            elif current != devices:
                raise RuntimeError(f"benchmark devices changed from {devices} to {current}")
            if runs[0] and runs[0][0].keys() != result.keys():
                changed = sorted(runs[0][0].keys() ^ result.keys())
                raise RuntimeError(f"benchmark set changed between runs: {changed}")
            if runs[0]:
                for case, values in result.items():
                    if values["throughput"] != runs[0][0][case]["throughput"]:
                        raise RuntimeError(f"benchmark throughput changed for {case!r}")
            runs[idx].append(result)
        if pair + 1 == pairs:
            noisy = [case for case, stats in summarize(runs).items()
                     if stats["max"] > 1.15 * stats["min"]]
            if not noisy:
                break
            print("Repeating both orders due to spread in", *noisy, flush=True)
    return runs, devices


def summarize(runs):
    summary = {}
    for case in sorted(runs[0][0]):
        base, head = [[r[case]["median_ns"] for r in leg] for leg in runs]
        ratios = [a / b for a, b in zip(base, head, strict=True)]
        summary[case] = {"base_ns": statistics.median(base), "head_ns": statistics.median(head),
                         "paired_speedup": statistics.median(ratios), "min": min(ratios), "max": max(ratios)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("bench", help="Criterion target from the selected harness revision")
    parser.add_argument("--features", action="append", default=[], help="Cargo feature list for both builds")
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument("--quick", action="store_true", help="use Criterion quick mode on both revisions")
    parser.add_argument("--output", type=Path, help="write raw Criterion samples and run metadata as JSON")
    parser.add_argument("pattern")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--harness", help="revision supplying the benchmark source (defaults to head)")
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("use at least two pairs to alternate execution order")
    if args.output:
        args.output = args.output.resolve()
        if args.output.exists():
            parser.error(f"{args.output} already exists")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(output("git", "rev-parse", "--show-toplevel"))
    os.chdir(root)

    def commit(ref):
        return output("git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}")

    revisions = [commit(args.base), commit(args.head)]
    source = commit(args.harness) if args.harness else revisions[1]
    try:
        harness = harness_files(source, args.bench)
    except ValueError as exc:
        parser.error(str(exc))
    flags = ["--no-default-features"] if args.no_default_features else []
    for features in args.features:
        flags.extend(["--features", features])
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    host = host_info()
    print("base, head", *revisions, "harness", source, "flags", *flags)
    print(host["platform"], host["rustc"], host["env"], *host["cpu"], flush=True)
    with tempfile.TemporaryDirectory(prefix="criterion-pair-") as directory:
        work = Path(directory)
        target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target")).resolve()
        executables = [build(rev, args.bench, harness, work, name, flags, target)
                       for rev, name in zip(revisions, ("base", "head"), strict=True)]
        runs, host["devices"] = paired_runs(executables, work, args.pattern, args.pairs, args.quick)
    summary = summarize(runs)
    if args.output:
        record = {"base": revisions[0], "head": revisions[1], "harness": source, "bench": args.bench,
                  "pattern": args.pattern, "cargo_flags": flags, "quick": args.quick, "host": host,
                  "base_runs": runs[0], "head_runs": runs[1], "summary": summary}
        with args.output.open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    print("pairs", len(runs[0]))
    print("case  base_ns  head_ns  paired_speedup  min..max")
    for case, stats in summary.items():
        print(f"{case}  {stats['base_ns']:.1f}  {stats['head_ns']:.1f}  "
              f"{stats['paired_speedup']:.3f}x  {stats['min']:.3f}..{stats['max']:.3f}")


if __name__ == "__main__":
    main()
