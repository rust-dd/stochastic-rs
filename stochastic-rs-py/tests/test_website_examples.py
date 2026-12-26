"""Run documentation examples in a fresh namespace per page against the installed wheel."""

import re
from pathlib import Path

import pytest

import stochastic_rs as sr

PACKAGE = Path(__file__).resolve().parents[1]
DOCS = PACKAGE.parent / "website" / "content" / "docs"
COLAB = DOCS / "tutorials" / "gpu-paths-on-colab.mdx"
GUIDES = [
    PACKAGE.parent / "README.md",
    PACKAGE / "README.md",
    DOCS / "python.mdx",
    DOCS / "getting-started" / "installation-python.mdx",
]
PYTHON_TAB = re.compile(r"""<Tab\s+value=["']Python["']\s*>(.*?)</Tab>""", re.DOTALL)
FENCE = re.compile(r"^[ \t]*```python\b[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)


def pages():
    for path in sorted(DOCS.rglob("*.mdx")):
        if path not in GUIDES and path != COLAB and PYTHON_TAB.search(path.read_text(encoding="utf-8")):
            yield pytest.param(path, id=str(path.relative_to(DOCS)))
    for path in GUIDES:
        name = path.relative_to(PACKAGE.parent).as_posix() if path.name == "README.md" else path.name
        yield pytest.param(path, id=name)


def examples(path):
    text = path.read_text(encoding="utf-8")
    for tab in PYTHON_TAB.finditer(text):
        assert FENCE.search(tab[1]), f"Python tab without code in {path}"
    blocks = list(FENCE.finditer(text))
    assert blocks, f"No Python examples in {path}"
    for block in blocks:
        offset = text.count("\n", 0, block.start(1))
        yield compile("\n" * offset + block[1], str(path), "exec")


@pytest.mark.parametrize("path", list(pages()))
def test_website_examples(path, monkeypatch, tmp_path):
    if path.name == "ai.mdx" and not hasattr(sr, "HestonNn"):
        pytest.skip("This page uses the optional ai feature")
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    for example in examples(path):
        exec(example, namespace)


def test_colab_host_example():
    host, *device = examples(COLAB)
    assert device
    # Compile every Python cell even when this build can only execute the CPU setup.
    namespace = {}
    exec(host, namespace)
    assert namespace["host"].shape == (4000, 512)


def test_colab_cuda_examples():
    try:
        sr.probe_device("cuda")
    except ValueError as error:
        if "no native CUDA runtime" in str(error):
            pytest.skip("This page uses the optional CUDA feature")
        raise
    namespace = {}
    for example in examples(COLAB):
        exec(example, namespace)
