#!/usr/bin/env python3
import csv
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from prepare_ms2_head_pilot import prepare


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
                            max_rows=65, cycles=4, validation_batches=3, historical_manifest=manifest)
            self.assertEqual(stats["transition_rows"], 64)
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
                self.assertEqual(foundation["inverse_evaluation_records"], 256)
                self.assertEqual(foundation["generation_evaluation_records"], 0)
                self.assertIsNone(foundation["telemetry"])
                self.assertFalse(foundation["blind_validation"])
                self.assertFalse(foundation["mobility_consensus_supervision"])
            self.assertTrue((output / "frag0" / "foundation_train.json").exists())
            with (output / "transitions.tsv").open() as handle:
                self.assertNotIn("VALSEQ", handle.read())
            plan = json.loads((output / "pilot_plan.json").read_text())
            self.assertIn("source-bounded", plan["claim"])
            self.assertEqual(plan["stage_updates"], 20)

    def test_invalid_bounds_and_non_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            prepared, training, manifest = self.fixture(directory)
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "missing", "/s", "/t")
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "a", "/s", "/t", cycles=65, historical_manifest=manifest)
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "b", "/s", "/t", max_rows=65537, historical_manifest=manifest)
            with self.assertRaises(ValueError):
                prepare(prepared, training, directory / "c", "/s", "/t", validation_batches=33, historical_manifest=manifest)
            output = directory / "pilot"
            prepare(prepared, training, output, "/s", "/t", max_rows=65, historical_manifest=manifest)
            with self.assertRaises(FileExistsError):
                prepare(prepared, training, output, "/s", "/t", max_rows=65, historical_manifest=manifest)
            self.assertEqual((directory / "source.tsv").read_text().count("PEPTIDE"), 512)


if __name__ == "__main__":
    unittest.main()
