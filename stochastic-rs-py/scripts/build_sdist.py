"""Build the PyPI source archive from the workspace root with a matching Cargo.lock."""

import argparse
from email.parser import BytesHeaderParser
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import tomllib


def packages(lock):
    return {
        (p["name"], p["version"], p.get("source"), p.get("checksum"))
        for p in tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    }


def check_release(root):
    with Path("Cargo.toml").open("rb") as manifest:
        version = tomllib.load(manifest)["workspace"]["package"]["version"]
    metadata = BytesHeaderParser().parsebytes((root / "PKG-INFO").read_bytes())
    if metadata["Version"] != version.replace("-rc.", "rc"):
        raise ValueError(f"PyPI version does not match Cargo {version}")
    status = "4 - Beta" if "-" in version else "5 - Production/Stable"
    if f"Development Status :: {status}" not in metadata.get_all("Classifier", []):
        raise ValueError(f"Expected {status} for {version}")
    if (
        os.environ.get("GITHUB_REF_TYPE") == "tag"
        and os.environ["GITHUB_REF_NAME"] != f"v{version}"
    ):
        raise ValueError(f"Release tag does not match Cargo {version}")


def build(output):
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        subprocess.run(
            [sys.executable, "-m", "maturin", "sdist", "--out", stage], check=True
        )
        (archive,) = stage.glob("*.tar.gz")
        with tarfile.open(archive) as source:
            source.extractall(stage, filter="data")
            root = stage / archive.name.removesuffix(".tar.gz")
            check_release(root)

            # Maturin omits the umbrella and kernel workspace members but copies the full lock.
            lock = root / "Cargo.lock"
            subprocess.run(
                ["cargo", "metadata", "--format-version=1"],
                cwd=root,
                stdout=subprocess.DEVNULL,
                check=True,
            )
            if added := packages(lock) - packages(Path("Cargo.lock")):
                raise ValueError(
                    f"Source distribution changed dependency pins: {added}"
                )

            output.mkdir(parents=True, exist_ok=True)
            with tarfile.open(output / archive.name, "w:gz") as result:
                for entry in source:
                    if entry.name == f"{root.name}/Cargo.lock":
                        entry.size = lock.stat().st_size
                        with lock.open("rb") as data:
                            result.addfile(entry, data)
                    else:
                        result.addfile(
                            entry, source.extractfile(entry) if entry.isfile() else None
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
