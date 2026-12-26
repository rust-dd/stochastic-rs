"""List public structs with at least one field and no private fields.

Run from the root with a fresh target directory to avoid mixing revisions.
Run on Apple Silicon macOS to include the Metal types. Other targets omit them
even with the metal feature enabled. These commands also include CUDA and surrogate types.

  export CARGO_TARGET_DIR="$(mktemp -d)"
  report_crate() {
    cargo +nightly rustdoc --locked --lib "$@" -- -Z unstable-options --output-format json
  }
  report_crate -p stochastic-rs-core --features unstable-dual-stream-rng &&
  report_crate -p stochastic-rs-distributions --features unstable-dual-stream-rng &&
  report_crate -p stochastic-rs-stochastic --features cuda,metal,accelerate &&
  report_crate -p stochastic-rs-copulas &&
  report_crate -p stochastic-rs-stats &&
  report_crate -p stochastic-rs-quant --features viz &&
  report_crate -p stochastic-rs-ai --features quant,viz &&
  report_crate -p stochastic-rs --features ai,viz &&
  python3 .github/scripts/public_structs.py "$CARGO_TARGET_DIR/doc" > public-structs.csv

Definition paths identify source modules, which may be private behind re-exports.
The CSV reports public new and Default implementations, including conditional
ones. Check the signatures before relying on either for a particular type.
Unit markers and fieldless structs have no fields to review. A new name or
a name shared by two modules in a crate requires a fresh classification.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

LIBRARIES = {"stochastic_rs"} | {
    "stochastic_rs_" + name
    for name in (
        "core",
        "distributions",
        "stochastic",
        "copulas",
        "stats",
        "quant",
        "ai",
    )
}


def classes():
    """Reviewed roles by defining crate. New types are deliberately left for review."""
    result = {}
    source = Path(__file__).with_name("struct_roles.txt")
    for line in source.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            crate, role, *names = line.split()
            for name in names:
                if (crate, name) in result or role not in {"a", "b", "c", "d"}:
                    raise ValueError(
                        f"Invalid or duplicate classification for {crate}::{name}"
                    )
                result[crate, name] = role
    return result


def constructors(item, index, paths):
    new = default = False
    for key in item["impls"]:
        impl = index[str(key)]["inner"]["impl"]
        if impl.get("is_negative") or impl.get("blanket_impl") is not None:
            continue
        trait = impl["trait"]
        if trait is not None:
            path = paths.get(str(trait["id"]), {}).get("path")
            default |= path == ["core", "default", "Default"]
            continue
        for child in impl["items"]:
            member = index[str(child)]
            if member["visibility"] == "public" and member["name"] == "new":
                new |= "function" in member["inner"]
    return new, default


def public_fields(kind, index):
    if not isinstance(kind, dict):
        return []
    if "plain" in kind:
        if kind["plain"]["has_stripped_fields"]:
            return []
        fields = kind["plain"]["fields"]
    else:
        fields = kind["tuple"]
    if any(key is None or index[str(key)]["visibility"] != "public" for key in fields):
        return []
    return fields


def scan(doc, roles):
    index, paths = doc["index"], doc["paths"]
    crate = index[str(doc["root"])]["name"].removeprefix("stochastic_rs_")
    candidates = []
    for key, entry in index.items():
        if entry["crate_id"] or entry["visibility"] != "public":
            continue
        item = entry["inner"].get("struct")
        if item is None or key not in paths:
            continue
        fields = public_fields(item["kind"], index)
        if fields:
            candidates.append((key, entry, item, len(fields)))

    counts = Counter(entry["name"] for _, entry, _, _ in candidates)
    for key, entry, item, size in candidates:
        name = entry["name"]
        role = roles.get((crate, name), "review") if counts[name] == 1 else "review"
        new, default = constructors(item, index, paths)
        protected = any(
            attr in ("non_exhaustive", "#[non_exhaustive]") for attr in entry["attrs"]
        )
        flags = ["yes" if flag else "no" for flag in (new, default, protected)]
        yield ("::".join(paths[key]["path"]), role, size, *flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="directory with rustdoc JSON files"
    )
    args = parser.parse_args()
    roles = classes()
    files = sorted(args.directory.glob("*.json"))
    rows = []
    seen = set()
    for file in files:
        doc = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not {"root", "paths", "index"} <= doc.keys():
            continue
        root = doc["index"][str(doc["root"])]["name"]
        if root not in LIBRARIES:
            continue
        if root in seen:
            parser.error(f"duplicate crate {root}")
        seen.add(root)
        rows.extend(scan(doc, roles))
    if LIBRARIES - seen:
        parser.error("missing rustdoc JSON for " + ", ".join(sorted(LIBRARIES - seen)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("definition_path", "class", "fields", "new", "default", "non_exhaustive")
    )
    writer.writerows(sorted(rows, key=lambda row: (row[1], row[0])))
    print(
        f"{len(seen)} libraries, {len(rows)} structs, {sum(r[1] == 'review' for r in rows)} to classify",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
