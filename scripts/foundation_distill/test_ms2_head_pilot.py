#!/usr/bin/env python3
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from prepare_ms2_head_pilot import prepare, _historical_train_sequences


class PilotPreparationTests(unittest.TestCase):
    def fixture(self, directory):
        table = directory / "source.tsv"
        with table.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["sequence", "precursor_charge", "precursor_mz", "intensity"])
            for i in range(256):
                sequence = "PEPTIDE" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i // 26] + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i % 26]
                for j in range(2):
                    writer.writerow([sequence, 2, 500 + i, j])
            writer.writerow(["VALSEQ", 2, 999, 0])
        prepared = directory / "source.yaml"
        prepared.write_text(yaml.safe_dump({"corpus": {"sources": [
            {"id": "openswath_finetuning", "path": str(table)}]}}))
        training = directory / "training.json"
        training.write_text(json.dumps({"foundation": {
            "model": {"peptide": {"graph_hidden_dim": 128, "transformer_ff_dim": 1280},
                       "specialists": {}, "inverse": {"model_dim": 320}},
            "inverse_weight": 0.5, "resume_from_epoch": 20,
            "mobility_consensus_supervision": True,
            "holdout_accessions": ["PXD010012"],
            "inverse_evaluation_records": 256,
            "generation_evaluation_records": 0}}))
        manifest = directory / "historical.tsv"
        with manifest.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["sequence", "partition"])
            for i in range(256):
                sequence = "PEPTIDE" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i // 26] + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i % 26]
                writer.writerow([sequence, "train"])
            writer.writerow(["VALSEQ", "validation"])
        return prepared, training, manifest

    def test_two_bounded_arms_preserve_frozen_and_inverse_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            prepared, training, manifest = self.fixture(directory)
            output = directory / "pilot"
            stats = prepare(prepared, training, output, "/student", "/teacher",
                            max_rows=513, cycles=4, validation_batches=3, historical_manifest=manifest)
            self.assertEqual(stats["transition_rows"], 512)
            self.assertEqual(set(stats["arms"]), {"baseline", "ctx0"})
            for name in ("baseline", "ctx0"):
                config = json.loads((output / name / "foundation_train.json").read_text())
                foundation = config["foundation"]
                self.assertEqual(foundation["batch_size"], 8)
                self.assertEqual(foundation["property_batch_size"], 16)
                self.assertEqual(foundation["max_train_batches_per_epoch"], 4)
                self.assertEqual(foundation["max_validation_batches"], 3)
                self.assertEqual(foundation["seed"], 20261218)
                self.assertEqual(foundation["init_seed"], 20261218)
                self.assertEqual(foundation["normalization_checkpoint"], "/student")
                self.assertEqual(foundation["inverse_evaluation_records"], 0)
                self.assertEqual(foundation["generation_evaluation_records"], 0)
                self.assertEqual(foundation["inverse_weight"], 0.5)
                self.assertEqual(foundation["model"]["inverse"]["model_dim"], 320)
                self.assertIsNone(foundation["telemetry"])
                self.assertFalse(foundation["blind_validation"])
                self.assertFalse(foundation["mobility_consensus_supervision"])
            self.assertFalse((output / "frag0").exists())
            self.assertFalse((output / "both0").exists())
            with (output / "transitions.tsv").open() as handle:
                self.assertNotIn("VALSEQ", handle.read())
            plan = json.loads((output / "pilot_plan.json").read_text())
            self.assertIn("source-bounded", plan["claim"])
            self.assertEqual(plan["stage_updates"], 20)

    def test_manifest_prefix_is_bounded_and_conflicts_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.tsv"
            path.write_text("sequence\tpartition\nPEPTIDE\ttrain\nOTHERSEQ\ttest\nPEPTIDE\tvalidation\n")
            with patch("prepare_ms2_head_pilot.MAX_MANIFEST_ENTRIES", 2):
                partitions, count = _historical_train_sequences(path)
                self.assertEqual(count, 2)
                self.assertEqual(partitions, {"PEPTIDE": "train", "OTHERSEQ": "test"})
            with self.assertRaisesRegex(ValueError, "conflicting"):
                _historical_train_sequences(path)

    def test_historical_nontrain_and_unknown_are_excluded_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            prepared, training, manifest = self.fixture(directory)
            with (directory / "source.tsv").open("a") as handle:
                handle.write("TESTSEQ\t2\t1000\t0\nUNKNOWNSEQ\t2\t1001\t0\n")
            with manifest.open("a") as handle:
                handle.write("TESTSEQ\ttest\n")
            output = directory / "pilot"
            prepare(prepared, training, output, "/s", "/t", max_rows=515, historical_manifest=manifest)
            plan = json.loads((output / "pilot_plan.json").read_text())
            self.assertEqual(plan["historical_filtering"]["excluded_historical_nontrain_precursors"], 2)
            self.assertEqual(plan["historical_filtering"]["excluded_unknown_precursors"], 1)
            text = (output / "transitions.tsv").read_text()
            for excluded in ("VALSEQ", "TESTSEQ", "UNKNOWNSEQ"):
                self.assertNotIn(excluded, text)

    def test_unknown_fraction_and_protected_source_fail_before_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            prepared, training, manifest = self.fixture(directory)
            with (directory / "source.tsv").open("a") as handle:
                for i in range(20):
                    handle.write("UNKNOWN" + chr(65 + i) + "\t2\t1001\t0\n")
            output = directory / "pilot"
            with self.assertRaisesRegex(ValueError, "unknown precursor fraction"):
                prepare(prepared, training, output, "/s", "/t", max_rows=600, historical_manifest=manifest)
            self.assertFalse(output.exists())
            config = json.loads(training.read_text())
            config["foundation"]["holdout_accessions"] = ["openswath_finetuning"]
            training.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "protected holdout"):
                prepare(prepared, training, output, "/s", "/t", historical_manifest=manifest)
            self.assertFalse(output.exists())

    def test_invalid_bounds_and_non_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            prepared, training, manifest = self.fixture(directory)
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "missing", "/s", "/t")
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "a", "/s", "/t", cycles=65, historical_manifest=manifest)
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "b", "/s", "/t", max_rows=513537, historical_manifest=manifest)
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "c", "/s", "/t", validation_batches=33, historical_manifest=manifest)
            output = directory / "pilot"
            prepare(prepared, training, output, "/s", "/t", max_rows=513, historical_manifest=manifest)
            with self.assertRaises(FileExistsError):
                prepare(prepared, training, output, "/s", "/t", max_rows=513, historical_manifest=manifest)
            self.assertEqual((directory / "source.tsv").read_text().count("PEPTIDE"), 512)


if __name__ == "__main__":
    unittest.main()
