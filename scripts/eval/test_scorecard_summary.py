import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecard_summary as ss  # noqa: E402


def score(label, task, index, target, prediction):
    return {"label": label, "task": task, "corpus_record_index": str(index),
            "target": str(target), "prediction": str(prediction)}


class Summary(unittest.TestCase):
    def test_ccs_relative_error_by_charge_and_ablation_labels(self):
        scores = [
            score("m", "ccs", 1, 400.0, 404.0),   # +1% at z2
            score("m", "ccs", 2, 400.0, 392.0),   # -2% at z2
            score("m", "ccs", 3, 600.0, 618.0),   # +3% at z3
            score("m", "ccs", 4, 800.0, "NA"),    # not scored
            score("m@unknown", "ccs", 1, 400.0, 440.0),
            score("m", "ms2", 5, 1.0, 0.9),
            score("m", "rt", 6, 10.0, 12.0),
        ]
        charges = {"1": "2", "2": "2", "3": "3", "4": "4"}
        rows = {(r["label"], r["task"], r["group"]): r for r in ss.summarize(scores, charges)}
        overall = rows[("m", "ccs", "all")]
        self.assertEqual(overall["n"], 3)
        self.assertAlmostEqual(overall["median_rel_pct"], 2.0)
        self.assertAlmostEqual(overall["bias"], (4 - 8 + 18) / 3)
        self.assertAlmostEqual(rows[("m", "ccs", "z2")]["median_rel_pct"], 1.5)
        self.assertAlmostEqual(rows[("m", "ccs", "z3")]["median_rel_pct"], 3.0)
        self.assertNotIn(("m", "ccs", "z4+"), rows)
        self.assertAlmostEqual(rows[("m@unknown", "ccs", "all")]["median_rel_pct"], 10.0)
        self.assertAlmostEqual(rows[("m", "ms2", "all")]["mean_cosine"], 0.9)
        self.assertAlmostEqual(rows[("m", "rt", "all")]["mae"], 2.0)
        # Without meta there is no charge breakdown.
        self.assertEqual({r["group"] for r in ss.summarize(scores, {})}, {"all"})

    def test_charge_groups(self):
        self.assertEqual([ss.charge_group(z) for z in ("1", "2", "3", "4", "6", "NA")],
                         ["z1", "z2", "z3", "z4+", "z4+", "z?"])


if __name__ == "__main__":
    unittest.main()
