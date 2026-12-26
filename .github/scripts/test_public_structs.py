"""Small rustdoc fragments pin which structs require a construction review."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from public_structs import classes, scan


def fixture():
    item = {
        "name": "BsmParams",
        "crate_id": 0,
        "visibility": "public",
        "attrs": [],
        "inner": {
            "struct": {
                "kind": {"plain": {"fields": [2], "has_stripped_fields": False}},
                "impls": [3, 5],
            }
        },
    }
    return {
        "root": 0,
        "index": {
            "0": {
                "name": "stochastic_rs_quant",
                "crate_id": 0,
                "visibility": "public",
                "inner": {},
            },
            "1": item,
            "2": {"crate_id": 0, "visibility": "public", "inner": {"struct_field": {}}},
            "3": {
                "crate_id": 0,
                "visibility": "default",
                "inner": {"impl": {"trait": None, "items": [4]}},
            },
            "4": {
                "crate_id": 0,
                "visibility": "public",
                "name": "new",
                "inner": {"function": {}},
            },
            "5": {
                "crate_id": 0,
                "visibility": "default",
                "inner": {"impl": {"trait": {"id": 6}, "items": []}},
            },
        },
        "paths": {
            "1": {"path": ["stochastic_rs_quant", "BsmParams"]},
            "6": {"path": ["core", "default", "Default"]},
        },
    }


class PublicStructs(unittest.TestCase):
    def setUp(self):
        self.doc = fixture()
        self.entry = self.doc["index"]["1"]
        self.item = self.entry["inner"]["struct"]

    def rows(self):
        return list(scan(self.doc, classes()))

    def test_inherent_new_and_core_default(self):
        self.entry["attrs"] = ["non_exhaustive"]
        self.assertEqual(self.rows()[0][1:], ("a", 1, "yes", "yes", "yes"))
        self.doc["index"]["4"]["visibility"] = "crate"
        self.doc["paths"]["6"]["path"] = ["other", "Default"]
        self.assertEqual(self.rows()[0][3:], ("no", "no", "yes"))

    def test_stripped_private_and_fieldless_types_are_excluded(self):
        for kind in (
            {"plain": {"fields": [2], "has_stripped_fields": True}},
            {"tuple": [2, None]},
            "unit",
        ):
            self.item["kind"] = kind
            self.assertEqual(self.rows(), [])
        self.item["kind"] = {"tuple": [2]}
        self.assertEqual(len(self.rows()), 1)
        self.doc["index"]["2"]["visibility"] = "default"
        self.assertEqual(self.rows(), [])

    def test_new_and_ambiguous_names_need_review(self):
        self.assertEqual(list(scan(self.doc, {}))[0][1], "review")
        self.doc["index"]["7"] = self.entry
        self.doc["paths"]["7"] = {
            "path": ["stochastic_rs_quant", "nested", "BsmParams"]
        }
        self.assertEqual([row[1] for row in self.rows()], ["review", "review"])

    def test_partial_inventory_is_not_a_release_report(self):
        with tempfile.TemporaryDirectory() as output:
            (Path(output) / "quant.json").write_text(
                json.dumps(self.doc), encoding="utf-8"
            )
            result = subprocess.run(
                [sys.executable, Path(__file__).with_name("public_structs.py"), output],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing rustdoc JSON for", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_external_reexports_are_counted_only_in_their_own_crate(self):
        self.entry["crate_id"] = 1
        self.assertEqual(self.rows(), [])
