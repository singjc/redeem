#!/usr/bin/env python3
"""Tests for acquisition_metadata (python3 -m unittest test_acquisition_metadata)."""
import csv
import gzip
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import acquisition_metadata as am

ONT = am.Ontology()


class ResolveNames(unittest.TestCase):
    def check(self, name, model=None, series="", vendor=""):
        r = ONT.resolve(name)
        self.assertEqual(r.model.model if r.model else None, model, name)
        if series:
            self.assertEqual(r.series, series, name)
        if vendor:
            self.assertEqual(r.vendor, vendor, name)

    def test_psi_ms_names_resolve_to_themselves(self):
        for model in ONT.models:
            self.check(model, model)

    def test_corpus_spellings(self):
        self.check("Q Exactive", "Q Exactive", "q_exactive", "thermo")
        self.check("q exactive hf", "Q Exactive HF")
        self.check("q exactive hf-x", "Q Exactive HF-X")
        self.check("Q Exactive HF-X Orbitrap", "Q Exactive HF-X")
        self.check("orbitrap fusion lumos", "Orbitrap Fusion Lumos")
        self.check("Bruker timsTOF Pro", "timsTOF Pro", "timstof", "bruker")
        self.check("timsTOF Pro 2", "timsTOF Pro 2")
        self.check("SCIEX TripleTOF 5600+", "TripleTOF 5600+")
        self.check("TripleTOF 5600", "TripleTOF 5600")
        self.check("NT=Q Exactive;AC=MS:1001911", "Q Exactive")
        self.check("NT=Orbitrap Fusion Lumos;AC=MS:1002732", "Orbitrap Fusion Lumos")

    def test_ambiguous_and_generic(self):
        self.check("Q Exactive/Q Exactive HF", None, "q_exactive", "thermo")
        self.check("SCIEX instrument model", None, "", "sciex")
        self.check("Bruker Daltonics timsTOF series", "Bruker Daltonics timsTOF series", "timstof", "bruker")
        self.check("Orbitrap Exploris 480; timsTOF Pro 2", None)
        for missing in ("", "NA", "not available", "instrument"):
            self.assertFalse(ONT.resolve(missing).model)


class Filenames(unittest.TestCase):
    def hint(self, raw):
        r = am.filename_hint(ONT, raw)
        return r.model.model if r.model else r.series

    def test_tokens(self):
        self.assertEqual(self.hint("20120611_EXQ1_MiBa_SA_HCT116_SILAC_1"), "q_exactive")
        self.assertEqual(self.hint("2019_QE_HFX_sample3"), "Q Exactive HF-X")
        self.assertEqual(self.hint("190312_Lumos_HLA_A2"), "Orbitrap Fusion Lumos")
        self.assertEqual(self.hint("HeLa_200ng_Astral_nDIA"), "Orbitrap Astral")
        self.assertEqual(self.hint("20230101_E480_hela"), "Orbitrap Exploris 480")
        self.assertEqual(self.hint("sample_Slot1-1_1_123.d"), "timstof")
        self.assertEqual(self.hint("plain_run_name"), "")

    def test_refine_with_project(self):
        project = [ONT.resolve("Q Exactive HF")]
        r = am.refine(am.filename_hint(ONT, "x_EXQ3_y"), project)
        self.assertEqual(r.model.model, "Q Exactive HF")
        self.assertTrue(am.consistent(r, project))
        self.assertFalse(am.consistent(am.filename_hint(ONT, "lumos_run"), project))


class Fields(unittest.TestCase):
    def test_activation(self):
        self.assertEqual(am.normalize_activation("NT=HCD;AC=MS:1000422"), "hcd")
        self.assertEqual(am.normalize_activation("beam-type collision-induced dissociation"), "hcd")
        self.assertEqual(am.normalize_activation("CID", "tof"), "beam_cid")
        self.assertEqual(am.normalize_activation("CID", "ion_trap"), "resonance_cid")
        self.assertEqual(am.normalize_activation("CID", "orbitrap"), "cid")
        self.assertEqual(am.normalize_activation("EThcD"), "ethcd")
        self.assertEqual(am.normalize_activation("ETD"), "etd")
        self.assertEqual(am.normalize_activation("not available"), "")

    def test_nce(self):
        self.assertEqual(am.parse_nce("25 NCE"), ("25", "nce"))
        self.assertEqual(am.parse_nce("25% NCE"), ("25", "nce"))
        self.assertEqual(am.parse_nce("NCE=25;30;35"), ("25;30;35", "nce"))
        self.assertEqual(am.parse_nce("35 eV"), ("35", "ev"))
        self.assertEqual(am.parse_nce("not available"), ("", ""))

    def test_acquisition(self):
        self.assertEqual(am.normalize_acquisition("NT=Data-dependent acquisition;AC=PRIDE:0000627"), "DDA")
        self.assertEqual(am.normalize_acquisition("Data-independent acquisition"), "DIA")
        self.assertEqual(am.normalize_acquisition("diaPASEF"), "diaPASEF")
        self.assertEqual(am.normalize_acquisition("ddaPASEF"), "ddaPASEF")

    def test_protocol_text(self):
        text = ("Peptides were analysed on an Orbitrap Fusion Lumos with FAIMS Pro. MS2 spectra were "
                "acquired by HCD with a normalized collision energy of 30% in the Orbitrap.")
        ev = am.protocol_evidence(text, ONT)
        self.assertEqual(ev["nce"], "30")
        self.assertEqual(ev["activation"], ["hcd"])
        self.assertTrue(ev["faims"])
        self.assertEqual(ev["models"], ["Orbitrap Fusion Lumos"])
        stepped = am.protocol_evidence("stepped NCE of 25, 30 and 35", ONT)
        self.assertEqual(stepped["nce"], "25;30;35")


class Survey(unittest.TestCase):
    def test_end_to_end_accession(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "PXD000001"
            (d / "reports").mkdir(parents=True)
            (d / "derived").mkdir()
            (d / "metadata.json").write_text(json.dumps({
                "instruments": [{"name": "Q Exactive"}, {"name": "Orbitrap Fusion Lumos"}],
                "dataProcessingProtocol": "HCD fragmentation, NCE 27.",
            }))
            with open(d / "reports" / "PXD000001.sdrf.tsv", "w") as fh:
                fh.write("source name\tcomment[instrument]\tcomment[dissociation method]\t"
                         "comment[collision energy]\tcomment[data file]\n")
                fh.write("s1\tNT=Q Exactive;AC=MS:1001911\tNT=HCD;AC=MS:1000422\t25 NCE\trunA.raw\n")
            header = ["raw_file", "instrument", "acquisition", "fragmentation", "nce", "sequence"]
            with gzip.open(d / "derived" / "training_precursors.tsv.gz", "wt") as fh:
                w = csv.writer(fh, delimiter="\t")
                w.writerow(header)
                for _ in range(3):
                    w.writerow(["runA", "", "DDA", "", "", "PEPTIDE"])
                    w.writerow(["2019_Lumos_runB", "", "DDA", "", "", "PEPTIDE"])
                w.writerow(["unknown_runC", "", "DDA", "", "", "PEPTIDE"])
            roles = {"accession": "PXD000001", "role": "train", "acquisition": "DDA", "instruments": ""}
            rows, summary = am.survey_accession(("PXD000001", "train", roles, str(root), False))
            by = {r["raw_file"]: r for r in rows}
            self.assertEqual(summary["sdrf_runs"], 1)
            a = by["runa"]
            self.assertEqual((a["instrument_model"], a["instrument_source"], a["activation"], a["nce"]),
                             ("Q Exactive", "sdrf", "hcd", "25"))
            self.assertEqual(a["acquisition"], "DDA")
            b = by["2019_lumos_runb"]
            self.assertEqual((b["instrument_model"], b["instrument_source"]), ("Orbitrap Fusion Lumos", "filename"))
            self.assertEqual((b["activation"], b["activation_source"]), ("hcd", "protocol_text"))
            self.assertEqual((b["nce"], b["nce_source"]), ("27", "protocol_text"))
            c = by["unknown_runc"]
            self.assertEqual(c["instrument_model"], "")
            self.assertEqual((c["vendor"], c["series"]), ("thermo", ""))
            self.assertEqual(int(c["rows"]), 1)


if __name__ == "__main__":
    unittest.main()
