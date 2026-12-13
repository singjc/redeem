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

    def test_instrument_and_holdout_groups(self):
        meta = [
            {"corpus_record_index": "1", "source": "v4_pxd010012_ms2_ab", "instrument": "NA",
             "context_key": "series:timstof|beam_cid", "charge": "2"},
            {"corpus_record_index": "2", "source": "v4_pxd000394_ms2_cd", "instrument": "Q Exactive",
             "context_key": "NA", "charge": "2"},
            {"corpus_record_index": "3", "source": "sciex_lib", "instrument": "TripleTOF 5600+",
             "context_key": "NA", "charge": "3"},
        ]
        extra = ss.record_groups(meta, True, {"PXD010012"})
        self.assertEqual(extra["1"], ["inst:timsTOF", "split:held-out"])
        self.assertEqual(extra["2"], ["inst:Orbitrap", "split:seen"])
        self.assertEqual(extra["3"], ["inst:SCIEX TOF", "split:seen"])
        # Structured keys without an instrument identity fall back to the raw instrument.
        fallback = [
            {"corpus_record_index": "4", "instrument": "Q Exactive", "context_key": "unknown"},
            {"corpus_record_index": "5", "instrument": "timsTOF Pro", "context_key": "vendor:bruker"},
            {"corpus_record_index": "6", "instrument": "NA", "context_key": "vendor:bruker"},
            {"corpus_record_index": "7", "instrument": "Q Exactive", "context_key": "series:timstof"},
        ]
        got = {k: v[0] for k, v in ss.record_groups(fallback, True, set()).items()}
        self.assertEqual(got, {"4": "inst:Orbitrap", "5": "inst:timsTOF", "6": "inst:other",
                               "7": "inst:timsTOF"})
        scores = [score("m", "ms2", 1, 1, 0.8), score("m", "ms2", 2, 1, 0.9), score("m", "rt", 3, 5, 6)]
        rows = {(r["label"], r["task"], r["group"]): r for r in ss.summarize(scores, {}, extra)}
        self.assertAlmostEqual(rows[("m", "ms2", "inst:timsTOF")]["mean_cosine"], 0.8)
        self.assertAlmostEqual(rows[("m", "ms2", "split:seen")]["mean_cosine"], 0.9)
        self.assertAlmostEqual(rows[("m", "rt", "inst:SCIEX TOF")]["mae"], 1.0)
        self.assertAlmostEqual(rows[("m", "ms2", "all")]["mean_cosine"], 0.85)

    def test_instrument_classes(self):
        cases = {"unknown|hcd": "unknown", "timsTOF HT": "timsTOF", "Orbitrap Astral|hcd": "Orbitrap Astral",
                 "ZenoTOF 7600": "SCIEX TOF", "series:q_exactive|hcd": "Orbitrap",
                 "vendor:thermo|tribrid|hcd": "Orbitrap", "LTQ Velos": "ion trap", "maXis": "other"}
        for name, cls in cases.items():
            self.assertEqual(ss.instrument_class(name), cls, name)

    def test_charge_groups(self):
        self.assertEqual([ss.charge_group(z) for z in ("1", "2", "3", "4", "6", "NA")],
                         ["z1", "z2", "z3", "z4+", "z4+", "z?"])


if __name__ == "__main__":
    unittest.main()
