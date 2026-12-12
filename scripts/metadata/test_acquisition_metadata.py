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
            if model not in am.GENERIC_MODELS:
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
        self.check("Bruker Daltonics timsTOF series", None, "timstof", "bruker")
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
        self.assertEqual(self.hint("20220917_TIMS01d_ErIt_SA_I943"), "timstof")
        self.assertEqual(self.hint("fetal_gut_gel_velos_72.mgf"), "LTQ Orbitrap Velos")
        self.assertEqual(self.hint("20220912_EMH_kidney_R2_7600_ZS_1_12"), "zenotof")
        self.assertEqual(self.hint("20200903_EXPL7_LC12_f1"), "exploris")
        self.assertEqual(self.hint("20200508_QE1_nLC1_GP"), "q_exactive")
        self.assertEqual(self.hint("plain_run_name"), "")

    def test_refine_with_project(self):
        project = [ONT.resolve("Q Exactive HF")]
        r = am.refine(am.filename_hint(ONT, "x_EXQ3_y"), project)
        self.assertEqual(r.model.model, "Q Exactive HF")
        self.assertTrue(am.consistent(r, project))
        self.assertFalse(am.consistent(am.filename_hint(ONT, "lumos_run"), project))
        sciex = [ONT.resolve("SCIEX instrument model")]
        zeno = am.refine(am.filename_hint(ONT, "x_7600_zs"), sciex, [ONT.resolve("ZenoTOF 7600")])
        self.assertTrue(am.consistent(zeno, sciex))
        self.assertEqual(zeno.model.model, "ZenoTOF 7600")
        # Two candidate models in the hinted series: stay at series level.
        tims = [ONT.resolve("Bruker Daltonics timsTOF series"), ONT.resolve("timsTOF SCP")]
        r = am.refine(am.filename_hint(ONT, "tims01d_x"), tims, [ONT.resolve("timsTOF HT")])
        self.assertEqual((r.model, r.series), (None, "timstof"))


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
        self.assertEqual(am.resolve_cid("cid", "orbitrap", "thermo"), "resonance_cid")
        self.assertEqual(am.resolve_cid("cid", "", ""), "cid")

    def test_nce(self):
        self.assertEqual(am.parse_nce("25 NCE"), ("25", "nce"))
        self.assertEqual(am.parse_nce("25% NCE"), ("25", "nce"))
        self.assertEqual(am.parse_nce("NCE=25;30;35"), ("25;30;35", "nce"))
        self.assertEqual(am.parse_nce("35 eV"), ("35", "ev"))
        self.assertEqual(am.parse_nce("not available"), ("", ""))
        self.assertEqual(am.parse_nce("NT=30 eV;AC=UO:0000266"), ("30", "ev"))
        self.assertEqual(am.parse_nce("NT=27;AC=MS:1000045"), ("27", "nce"))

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
        ev = am.protocol_evidence("fragmented with a collision energy of 35 eV.", ONT)
        self.assertEqual((ev["nce"], ev["energy_ev"]), ("", "35"))
        bare = am.protocol_evidence("HCD with a collision energy of 30.", ONT)
        self.assertEqual((bare["nce"], bare["energy_ev"]), ("", ""))
        self.assertEqual(am.protocol_evidence("HCD collision energy of 28%.", ONT)["nce"], "28")

    def test_faims_requires_faims_evidence(self):
        self.assertFalse(am.faims_from_mobility_text("trapped ion mobility spectrometry"))
        self.assertTrue(am.faims_from_mobility_text("FAIMS"))
        self.assertTrue(am.faims_from_mobility_text("high-field asymmetric waveform ion mobility spectrometry"))
        tims = am.resolve_run(ONT, "A", "train", "r", {"ion_mobility": "TIMS"}, Counter(), Counter(), [],
                              am.Resolution(), am.protocol_evidence("", ONT), {})
        self.assertEqual(tims["faims"], "")
        cv = am.resolve_run(ONT, "A", "train", "r", {"faims_cv": "-45"}, Counter(), Counter(), [],
                            am.Resolution(), am.protocol_evidence("", ONT), {})
        self.assertEqual(cv["faims"], "yes")

    def test_hybrid_analyzer_only_from_evidence(self):
        empty = am.protocol_evidence("", ONT)
        elite = am.resolve_run(ONT, "A", "train", "r", {}, Counter({("Orbitrap Elite", "DDA", "HCD", ""): 5}),
                               Counter(), [], am.Resolution(), empty, {})
        self.assertEqual(am.context_key(am.settle_analyzer(elite)), "Orbitrap Elite|hcd")
        lumos = am.resolve_run(ONT, "A", "train", "r",
                               {"instrument": "Orbitrap Fusion Lumos", "ms2_analyzer": "ion trap",
                                "activation": "CID"}, Counter(), Counter(), [], am.Resolution(), empty, {})
        self.assertEqual(am.context_key(am.settle_analyzer(lumos)),
                         "Orbitrap Fusion Lumos|resonance_cid|ms2=ion_trap")

    def test_unitless_protocol_energy_is_nce_only_on_thermo_orbitrap_hcd(self):
        proto = am.protocol_evidence("HCD fragmentation with stepped collision energy of 25.5, 27 and 30.", ONT)
        self.assertEqual((proto["nce"], proto["energy_unitless"]), ("", "25.5;27;30"))
        qe = am.resolve_run(ONT, "A", "train", "r", {}, Counter({("Q Exactive", "DDA", "HCD", ""): 5}),
                            Counter(), [], am.Resolution(), proto, {})
        self.assertEqual((qe["nce"], qe["nce_unit"]), ("25.5;27;30", "nce"))
        tof = am.resolve_run(ONT, "A", "train", "r", {}, Counter({("timsTOF Pro", "DDA", "CID", ""): 5}),
                             Counter(), [], am.Resolution(), proto, {})
        self.assertEqual(tof["nce"], "")

    def test_dotd_name_hint_survives_stem(self):
        run = am.resolve_run(ONT, "A", "train", am.stem("sample_Slot1-1_1_123.d"), {}, Counter(), Counter(), [],
                             am.Resolution(), am.protocol_evidence("", ONT), {}, raw_name="sample_Slot1-1_1_123.d")
        self.assertEqual(run["series"], "timstof")

    def test_column_counts_paths_and_truncation(self):
        import gzip as gz
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "operator's data"
            d.mkdir()
            path = d / "t.tsv.gz"
            with gz.open(path, "wt") as fh:
                fh.write("raw_file\tinstrument\nA.d\tX\nA.d\tX\n")
            names = {}
            counts = am.column_counts(path, ["instrument"], names=names)
            self.assertEqual(counts["a"][("X",)], 2)
            self.assertEqual(names["a"], "A.d")
            path.write_bytes(path.read_bytes()[:-8])  # drop the gzip footer
            with self.assertRaises(RuntimeError):
                am.column_counts(path, ["instrument"])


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
            header = ["sequence", "nce", "fragmentation", "instrument", "acquisition", "raw_file"]
            with gzip.open(d / "derived" / "training_precursors.tsv.gz", "wt") as fh:
                w = csv.writer(fh, delimiter="\t")
                w.writerow(header)
                for _ in range(3):
                    w.writerow(["PEPTIDE", "", "", "", "DDA", "runA"])
                    w.writerow(["PEPTIDE", "", "", "", "DDA", "2019_Lumos_runB"])
                w.writerow(["PEPTIDE", "", "", "Q Exactive", "DDA", "unknown_runC"])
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
            self.assertEqual((c["instrument_model"], c["instrument_source"]), ("Q Exactive", "derived"))
            self.assertEqual(int(c["rows"]), 1)
            self.assertEqual(int(b["rows"]), 3)

    def test_uniform_sdrf_overridden_by_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "PXD000002"
            (d / "reports").mkdir(parents=True)
            (d / "metadata.json").write_text(json.dumps(
                {"instruments": [{"name": "Q Exactive HF-X"}, {"name": "Orbitrap Exploris 480"}]}))
            with open(d / "reports" / "x_community_annotated.sdrf.tsv", "w") as fh:
                fh.write("comment[instrument]\tcomment[data file]\n")
                fh.write("NT=q exactive hf-x;AC=MS:1002877\t20200114_QE6_LC6_r2.raw\n")
                fh.write("NT=q exactive hf-x;AC=MS:1002877\t20200903_EXPL7_LC12_f1.raw\n")
            roles = {"accession": "PXD000002", "role": "train"}
            rows, summary = am.survey_accession(("PXD000002", "train", roles, tmp, False))
            by = {r["raw_file"]: r for r in rows}
            self.assertTrue(summary["sdrf_uniform_instrument_suspect"])
            self.assertEqual(by["20200114_qe6_lc6_r2"]["instrument_model"], "Q Exactive HF-X")
            expl = by["20200903_expl7_lc12_f1"]
            self.assertEqual((expl["instrument_model"], expl["instrument_source"]),
                             ("Orbitrap Exploris 480", "filename_over_sdrf"))

    def test_fragment_table_activation_and_row_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "PXD000003" / "derived"
            d.mkdir(parents=True)
            with gzip.open(d / "training_precursors.tsv.gz", "wt") as fh:
                fh.write("raw_file\tinstrument\tacquisition\tfragmentation\tnce\n")
                fh.write("r1\tOrbitrap Fusion Lumos\tDDA\t\t\n" * 2)
            with gzip.open(d / "training_fragments.tsv.gz", "wt") as fh:
                fh.write("scan\traw_file\tinstrument\tfragmentation\tnce\n")
                fh.write("1\tr1\tOrbitrap Fusion Lumos\tCID\t35\n" * 3)
            rows, _ = am.survey_accession(("PXD000003", "train", {}, tmp, True))
            r = rows[0]
            self.assertEqual((r["rows"], r["fragment_rows"]), (2, 3))
            self.assertEqual((r["activation"], r["activation_source"], r["activation_confidence"]),
                             ("resonance_cid", "derived", "high"))
            self.assertEqual((r["nce"], r["acquisition"]), ("35", "DDA"))

    def test_tof_hcd_label_is_beam_cid(self):
        run = am.resolve_run(ONT, "A", "train", "x.d", {}, Counter({("timsTOF Pro", "DDA", "HCD", ""): 5}),
                             Counter(), [], am.Resolution(), am.protocol_evidence("", ONT), {})
        self.assertEqual((run["instrument_model"], run["activation"]), ("timsTOF Pro", "beam_cid"))

    def test_filename_overrides_copied_project_instrument(self):
        project = [ONT.resolve("Q Exactive")]
        run = am.resolve_run(ONT, "A", "train", "adult_colon_brp_elite_50_f01", {},
                             Counter({("Q Exactive", "DDA", "HCD", ""): 5}), Counter(), project,
                             project[0], am.protocol_evidence("", ONT), {})
        self.assertEqual((run["instrument_model"], run["instrument_source"], run["activation"]),
                         ("Orbitrap Elite", "filename_over_project", "hcd"))
        # A generic token ('fusion' in a sample name) does not override.
        run = am.resolve_run(ONT, "A", "train", "gfp_fusion_r1", {},
                             Counter({("Q Exactive", "DDA", "HCD", ""): 5}), Counter(), project,
                             project[0], am.protocol_evidence("", ONT), {})
        self.assertEqual(run["instrument_model"], "Q Exactive")

    def test_merge_reanalysed_runs(self):
        base = {c: "" for c in am.OUT_COLUMNS}
        reanalysis = dict(base, accession="PXD004452", raw_file="x", instrument_model="Q Exactive",
                          series="q_exactive", vendor="thermo", ms2_analyzer="orbitrap", activation="hcd",
                          instrument_confidence="medium", activation_source="derived",
                          activation_confidence="high")
        original = dict(base, accession="PXD039339", raw_file="x", instrument_model="Orbitrap Elite",
                        series="ltq_orbitrap", vendor="thermo", ms2_analyzer="ion_trap",
                        activation="resonance_cid", instrument_confidence="high",
                        activation_source="ontology_default", activation_confidence="low")
        merged = am.merge_reanalysed_runs([reanalysis, original])
        self.assertEqual((merged["instrument_model"], merged["activation"]), ("Orbitrap Elite", "hcd"))
        tof = dict(original, instrument_model="TripleTOF 6600", series="tripletof", ms2_analyzer="tof")
        self.assertEqual(am.merge_reanalysed_runs([reanalysis, tof])["activation"], "beam_cid")

    def test_orbitrap_only_cid_label_is_hcd(self):
        run = am.resolve_run(ONT, "A", "train", "r", {}, Counter({("Orbitrap Exploris 480", "DDA", "CID", ""): 5}),
                             Counter(), [], am.Resolution(), am.protocol_evidence("", ONT), {})
        self.assertEqual(run["activation"], "hcd")
        lumos = am.resolve_run(ONT, "A", "train", "r", {}, Counter({("Orbitrap Fusion Lumos", "DDA", "CID", ""): 5}),
                               Counter(), [], am.Resolution(), am.protocol_evidence("", ONT), {})
        self.assertEqual(lumos["activation"], "resonance_cid")


class Export(unittest.TestCase):
    def test_export_run_accession_source_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "survey").mkdir()
            base = {c: "" for c in am.OUT_COLUMNS}
            runs = [
                dict(base, accession="PXD000001", raw_file="20120611_exq1_run_a", rows="190", instrument_model="Q Exactive HF",
                     series="q_exactive", vendor="thermo", ms2_analyzer="orbitrap", activation="hcd",
                     mobility="none", nce="25;30;35", nce_unit="nce", acquisition="DDA",
                     instrument_confidence="high"),
                dict(base, accession="PXD000001", raw_file="run_b", rows="10", vendor="thermo",
                     activation="hcd", acquisition="DDA"),
                # Same raw key in a later reanalysis accession: the original (lowest) accession wins.
                dict(base, accession="PXD000002", raw_file="20120611_exq1_run_a", rows="5",
                     instrument_model="timsTOF Pro", series="timstof", vendor="bruker", ms2_analyzer="tof",
                     activation="beam_cid", mobility="tims", nce="20;59", nce_unit="ev"),
                # Two more shared distinctive files corroborate that PXD000002 reanalyses PXD000001.
                dict(base, accession="PXD000001", raw_file="20120611_exq1_run_b2", rows="1"),
                dict(base, accession="PXD000002", raw_file="20120611_exq1_run_b2", rows="1"),
                dict(base, accession="PXD000001", raw_file="20120611_exq1_run_c3", rows="1"),
                dict(base, accession="PXD000002", raw_file="20120611_exq1_run_c3", rows="1"),
                # A distinctive-looking name shared once by otherwise unrelated datasets is a
                # coincidence, not a reanalysis.
                dict(base, accession="PXD000001", raw_file="control_sample_01", rows="1", vendor="thermo"),
                dict(base, accession="PXD000003", raw_file="control_sample_01", rows="1", vendor="bruker"),
                # A generic name reused by two independent datasets is never merged.
                dict(base, accession="PXD000001", raw_file="run1", rows="1", instrument_model="Q Exactive",
                     series="q_exactive", vendor="thermo", ms2_analyzer="orbitrap", activation="hcd"),
                dict(base, accession="PXD000002", raw_file="run1", rows="1", instrument_model="timsTOF Pro",
                     series="timstof", vendor="bruker", ms2_analyzer="tof", activation="beam_cid"),
            ]
            with open(tmp / "survey" / "run_acquisition_metadata.tsv", "w") as fh:
                w = csv.DictWriter(fh, am.OUT_COLUMNS, delimiter="\t")
                w.writeheader()
                w.writerows(runs)
            (tmp / "corpus.yaml").write_text(
                "corpus:\n  sources:\n"
                "  - id: phl\n    path: /x/phl004_s32.csv\n    metadata: {instrument: SCIEX TripleTOF 5600+}\n"
                "  - id: v4_pxd000001_ms2_abc\n    path: /x/v4_pxd000001_ms2_abc.tsv.gz\n    metadata: {}\n"
                "  - id: mystery\n    path: /x/lib.tsv\n    metadata: {instrument: null}\n")
            am.main(["export", "--survey", str(tmp / "survey"), "--out", str(tmp / "out"),
                     "--corpus", str(tmp / "corpus.yaml")])
            with open(tmp / "out" / "acquisition_context.tsv") as fh:
                rows = {r["key"]: r for r in csv.DictReader(fh, delimiter="\t")}
            run_a = rows["20120611_exq1_run_a"]
            self.assertEqual((run_a["instrument_model"], run_a["accession"]),
                             ("Q Exactive HF", "PXD000001;PXD000002"))
            self.assertNotIn("run1", rows)
            self.assertNotIn("control_sample_01", rows)
            self.assertEqual(rows["pxd000003/control_sample_01"]["vendor"], "bruker")
            self.assertEqual(rows["pxd000001/run1"]["context_key"], "Q Exactive|hcd")
            self.assertEqual(rows["pxd000002/run1"]["context_key"], "timsTOF Pro|beam_cid")
            self.assertEqual(rows["run_b"]["vendor"], "thermo")
            acc = rows["pxd000001"]
            self.assertEqual((acc["instrument_model"], acc["nce"], acc["nce_stepped"]), ("Q Exactive HF", "30", "1"))
            phl = rows["source:phl"]
            self.assertEqual((phl["instrument_model"], phl["activation"], phl["mobility"]),
                             ("TripleTOF 5600+", "beam_cid", "none"))
            self.assertEqual(rows["source:v4_pxd000001_ms2_abc"]["accession"], "PXD000001")
            # Evidence-free source rows stay in the audit but never shadow labels in the lookup.
            self.assertNotIn("source:mystery", rows)
            with open(tmp / "out" / "source_context_audit.tsv") as fh:
                audit = {r["key"]: r for r in csv.DictReader(fh, delimiter="\t")}
            self.assertEqual(audit["source:mystery"]["context_key"], "unknown")
            report = json.loads((tmp / "out" / "export_report.json").read_text())
            self.assertEqual(report["resolved_key_collisions"], 3)
            self.assertEqual(report["unresolved_sources"], [["mystery", ""]])
            vocab = json.loads((tmp / "out" / "acquisition_vocab.json").read_text())
            self.assertEqual(vocab["activation"][0], "unknown")
            self.assertNotIn("Bruker Daltonics timsTOF series", vocab["instrument_model"])
            self.assertEqual(acc["context_key"], "Q Exactive HF|hcd")
            self.assertEqual(rows["run_b"]["context_key"], "vendor:thermo|hcd")
            self.assertEqual(phl["context_key"], "TripleTOF 5600+|beam_cid")
            self.assertEqual(rows["label:sciex tripletof 5600+"]["context_key"], "TripleTOF 5600+|beam_cid")
            self.assertEqual(rows["label:bruker daltonics timstof series"]["context_key"],
                             "series:timstof|beam_cid")
            with open(tmp / "out" / "instrument_context_vocab.tsv") as fh:
                cv = list(csv.DictReader(fh, delimiter="\t"))
            by_key = {r["key"]: r for r in cv}
            self.assertEqual(cv[0]["key"], "unknown")
            self.assertEqual([int(r["id"]) for r in cv], list(range(len(cv))))

            def chain(key):
                out = [key]
                while out[-1] != "unknown":
                    out.append(cv[int(by_key[out[-1]]["parent_id"])]["key"])
                return out
            self.assertEqual(chain("Q Exactive HF|hcd|faims"),
                             ["Q Exactive HF|hcd|faims", "series:q_exactive|hcd|faims", "vendor:thermo|hcd|faims",
                              "unknown|hcd|faims", "unknown"])
            qe = by_key["Q Exactive HF|hcd"]
            self.assertEqual(vocab["series"][int(qe["series_id"])], "q_exactive")
            self.assertEqual(vocab["activation"][int(qe["activation_id"])], "hcd")
            self.assertEqual(int(by_key["Q Exactive HF"]["activation_id"]), 0)
            # Hybrid analyzer variants: appended after base rows, parent keeps the analyzer.
            variant = by_key["Orbitrap Fusion Lumos|resonance_cid|ms2=ion_trap"]
            self.assertGreater(int(variant["id"]), int(by_key["Orbitrap Fusion Lumos|resonance_cid"]["id"]))
            self.assertEqual(vocab["ms2_analyzer"][int(variant["ms2_analyzer_id"])], "ion_trap")
            self.assertEqual(chain("Orbitrap Fusion Lumos|resonance_cid|ms2=ion_trap"),
                             ["Orbitrap Fusion Lumos|resonance_cid|ms2=ion_trap",
                              "series:tribrid|resonance_cid|ms2=ion_trap", "vendor:thermo|resonance_cid",
                              "unknown|resonance_cid", "unknown"])
            self.assertNotIn("Orbitrap Fusion Lumos|hcd|ms2=orbitrap", by_key)
            # Every parent is strictly coarser (the Rust loader enforces this).
            comps = [c for c in cv[0] if c.endswith("_id") and c not in ("parent_id", "inference_id")]
            for r in cv[1:]:
                p = cv[int(r["parent_id"])]
                self.assertTrue(all(p[c] in ("0", r[c]) for c in comps), r["key"])
                self.assertLess(sum(p[c] != "0" for c in comps), sum(r[c] != "0" for c in comps), r["key"])

    def test_source_name_alias_and_energy_pair_consensus(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "survey").mkdir()
            base = {c: "" for c in am.OUT_COLUMNS}
            runs = [dict(base, accession="PXD000003", raw_file="a", rows="1", vendor="thermo", nce="30", nce_unit="ev"),
                    dict(base, accession="PXD000003", raw_file="b", rows="1", vendor="thermo", nce="30", nce_unit="nce")]
            with open(tmp / "survey" / "run_acquisition_metadata.tsv", "w") as fh:
                w = csv.DictWriter(fh, am.OUT_COLUMNS, delimiter="\t")
                w.writeheader()
                w.writerows(runs)
            (tmp / "corpus.yaml").write_text(
                "corpus:\n  sources:\n  - name: openswath\n    path: /x/a.tsv\n"
                "    metadata: {instrument: Q Exactive}\n")
            am.main(["export", "--survey", str(tmp / "survey"), "--out", str(tmp / "out"),
                     "--corpus", str(tmp / "corpus.yaml")])
            with open(tmp / "out" / "acquisition_context.tsv") as fh:
                rows = {r["key"]: r for r in csv.DictReader(fh, delimiter="\t")}
            self.assertEqual(rows["source:openswath"]["instrument_model"], "Q Exactive")
            acc = rows["pxd000003"]
            self.assertEqual((acc["nce"], acc["collision_energy_ev"]), ("", ""))
            (tmp / "corpus.yaml").write_text("corpus:\n  sources:\n  - path: /x/a.tsv\n")
            with self.assertRaises(SystemExit):
                am.main(["export", "--survey", str(tmp / "survey"), "--out", str(tmp / "out2"),
                         "--corpus", str(tmp / "corpus.yaml")])


if __name__ == "__main__":
    unittest.main()
