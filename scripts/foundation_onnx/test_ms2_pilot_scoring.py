#!/usr/bin/env python3
"""Deterministic tests for fixed-cohort pilot scoring and rejection gates."""
import csv
from pathlib import Path
import tempfile
import unittest

from score_ms2_pilot import load_predictions, score


class PilotScoringTests(unittest.TestCase):
    def fixture(self, root):
        targets = root / "targets.tsv"
        with targets.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, ["corpus_record_index", "task", "target", "fragments"], delimiter="\t")
            writer.writeheader()
            for task, target, fragments in [("rt", "10", ""), ("ccs", "400", ""),
                                             ("ms2", "", "0:0:1;0:1:0")]:
                writer.writerow(dict(corpus_record_index="1", task=task, target=target, fragments=fragments))
        original = root / "original.tsv"
        original.write_text("corpus_record_index\trt\tccs\tms2\n1\t10\t400\t1,0,0,0\n")
        return targets, original

    def test_identical_predictions_pass_all_accuracy_gates(self):
        with tempfile.TemporaryDirectory() as temporary:
            targets, original = self.fixture(Path(temporary))
            result = score(targets, original, original, original)
            self.assertTrue(result["accuracy_pass"])
            self.assertEqual(result["precursors"], 1)
            self.assertAlmostEqual(result["models"]["original"]["ms2"]["mean"], 1.0)

    def test_degraded_candidate_fails_each_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            targets, original = self.fixture(root)
            candidate = root / "bad.tsv"
            candidate.write_text("corpus_record_index\trt\tccs\tms2\n1\t11\t401\t0,1,0,0\n")
            result = score(targets, original, original, candidate)
            self.assertFalse(result["accuracy_pass"])
            self.assertEqual(result["accuracy_gates_vs_original"], dict(rt=False, ccs=False, ms2=False))

    def test_missing_precursor_is_not_silently_intersected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            targets, original = self.fixture(root)
            candidate = root / "missing.tsv"
            candidate.write_text("corpus_record_index\trt\tccs\tms2\n2\t10\t400\t1,0,0,0\n")
            with self.assertRaisesRegex(ValueError, "identity sets differ"):
                score(targets, original, original, candidate)

    def test_duplicate_and_nonfinite_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, original = self.fixture(root)
            text = original.read_text()
            original.write_text(text + "1\t10\t400\t1,0,0,0\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_predictions(original)
            original.write_text(text.replace("1,0,0,0", "nan,0,0,0"))
            with self.assertRaisesRegex(ValueError, "invalid four-channel"):
                load_predictions(original)
            original.write_text(text.replace("1,0,0,0", "1,0,0,0,invalid"))
            with self.assertRaises(ValueError):
                load_predictions(original)


if __name__ == "__main__":
    unittest.main()
