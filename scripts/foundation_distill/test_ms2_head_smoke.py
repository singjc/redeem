#!/usr/bin/env python3
"""Tests for the actual smoke config generator, not a reimplementation."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from prepare_ms2_head_smoke import bounded_table, prepare, VARIANTS


class SmokePreparationTests(unittest.TestCase):
    def fixture(self, directory):
        table = directory / "source.tsv"
        with table.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["sequence", "precursor_charge", "precursor_mz", "intensity"])
            for i in range(40):
                for j in range(4):
                    writer.writerow(["PEPTIDE" + str(i), 2, 500 + i, j])
        prepared = directory / "source.yaml"
        prepared.write_text(yaml.safe_dump({"corpus": {"sources": [
            {"id": "openswath_finetuning", "path": str(table)}]},
            "benchmark_manifest": "/must/not/use/full-corpus.tsv"}))
        training = directory / "training.json"
        training.write_text(json.dumps({"foundation": {"model": {
            "peptide": {"graph_hidden_dim": 128, "transformer_ff_dim": 1280},
            "specialists": {}, "inverse": {"model_dim": 320}},
            "inverse_weight": 0.5, "resume_from_epoch": 20,
            "mobility_consensus_supervision": True,
            "holdout_accessions": ["PXD010012"]}}))
        return table, prepared, training

    def test_bounded_prefix_discards_incomplete_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            table, _, _ = self.fixture(directory)
            stats = bounded_table(table, directory / "small.tsv", 65)
            self.assertEqual(stats, {"transition_rows": 64, "precursors": 16})
            with (directory / "small.tsv").open() as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(len(rows), 64)
            self.assertEqual(len(set(row["sequence"] for row in rows)), 16)

    def test_real_generator_emits_all_variants_and_no_full_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            _, source, config = self.fixture(directory)
            output = directory / "experiment"
            prepare(source, config, output, "/student", "/teacher", max_rows=65)
            run = yaml.safe_load((output / "prepared_run.yaml").read_text())
            self.assertNotIn("benchmark_manifest", run)
            self.assertIn("benchmark_build", run)
            self.assertEqual(run["corpus"]["sources"][0]["path"], str(output / "transitions.tsv"))
            for name, (ctx, frag) in VARIANTS.items():
                cfg = json.loads((output / name / "foundation_train.json").read_text())
                f = cfg["foundation"]
                specialist = f["model"]["specialists"]
                self.assertEqual((specialist["ms2_context_layers"], specialist["ms2_fragment_layers"]), (ctx, frag))
                self.assertEqual(f["teacher_initialization_checkpoint"], "/student")
                self.assertEqual(f["normalization_checkpoint"], "/student")
                self.assertEqual(f["teacher_checkpoint"], "/teacher")
                self.assertEqual(f["teacher_model"]["peptide"]["transformer_ff_dim"], 1280)
                self.assertEqual(f["model"]["peptide"]["transformer_ff_dim"], 640)
                self.assertEqual(f["inverse_weight"], 0.5)
                self.assertEqual(f["holdout_accessions"], [])
                self.assertFalse(f["mobility_consensus_supervision"])
                self.assertNotIn("resume_from_epoch", f)
                self.assertEqual(f["max_train_batches_per_epoch"], 2)
                self.assertEqual(f["max_validation_batches"], 1)
            with self.assertRaises(FileExistsError):
                prepare(source, config, output, "/student", "/teacher")

    def test_protected_source_is_not_smoke_trained(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            _, source, config = self.fixture(directory)
            run = yaml.safe_load(source.read_text())
            run["corpus"]["sources"][0]["id"] = "PXD010012"
            source.write_text(yaml.safe_dump(run))
            with self.assertRaisesRegex(ValueError, "protected holdout"):
                prepare(source, config, directory / "experiment", "/student", "/teacher",
                        source_id="PXD010012", max_rows=65)


if __name__ == "__main__":
    unittest.main()
