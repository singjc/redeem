"""Corpus manifest for dquartic pretraining: DIA runs already on Codon (and PXD046285).

Writes `name<TAB>group<TAB>role<TAB>instrument<TAB>path` for up to N files per group. Roles:
narrow = <= 4 Th windows (narrow-to-wide labels), wide = real wide-window DIA (overlay
pretraining, zero-shot evaluation). Window widths are confirmed by `dquartic extract`.
Usage: python3 corpus_manifest.py N > manifest.tsv
"""
import glob
import os
import sys

O = "/nfs/research/juan/singj/opendia"
P = "/hps/nobackup/juan/pride/reanalysis/raw-data"
W = "/nfs/research/juan/singj/dquartic/data"
# group, role, instrument-context key, glob
GROUPS = [
    ("proteobench_astral", "narrow", "Orbitrap Astral|hcd", f"{O}/proteobench-astral-entrapment/transfer/raw/*.raw"),
    ("pxd046285_2th", "narrow", "Orbitrap Astral|hcd", f"{W}/PXD046285/*DIA2Th*.raw"),
    ("pxd046285_8th", "wide", "Orbitrap Astral|hcd", f"{W}/PXD046285/*DIA8Th*.raw"),
    ("ci_astral_2th_mixed", "narrow", "Orbitrap Astral|hcd", f"{O}/ci-benchmark/data/astral/*.raw"),
    ("pb_d4_astral_hek", "narrow", "Orbitrap Astral|hcd", f"{O}/pridebench-20261130/data/D4/*.raw"),
    ("pb_d7_astral_proteobench", "narrow", "Orbitrap Astral|hcd", f"{O}/pridebench-20261130/data/D7/*.raw"),
    ("ci_exploris_mixed", "wide", "Orbitrap Exploris 480|hcd", f"{O}/ci-benchmark/data/exploris/*.raw"),
    ("pb_d5_mkh", "wide", "unknown", f"{O}/pridebench-20261130/data/D5/*.raw"),
    ("pb_d2_orbitrap_aif", "wide", "Q Exactive HF|hcd", f"{O}/pridebench-20261130/data/D2/*.raw"),
    ("pxd052856_qe", "wide", "Q Exactive|hcd", f"{P}/PXD052856/*.raw"),
    ("pxd048538_qehf_dia", "wide", "Q Exactive HF|hcd", f"{P}/PXD048538/*DIA*.raw"),
    ("pxd013658_qehfx", "wide", "Q Exactive HF-X|hcd", f"{P}/PXD013658/*.raw"),
    ("pxd014525_qe_phos", "wide", "Q Exactive|hcd", f"{P}/PXD014525/*DIA*.raw"),
    ("pxd038947_exploris_hydia", "wide", "Orbitrap Exploris 480|hcd", f"{P}/PXD038947/*.raw"),
    ("pxd043658_exploris_phos", "wide", "Orbitrap Exploris 480|hcd", f"{P}/PXD043658/*.raw"),
    ("pxd058009_lumos_phos", "wide", "Orbitrap Fusion Lumos|hcd", f"{P}/PXD058009/*.raw"),
    ("pxd022992_lumos_phos", "wide", "Orbitrap Fusion Lumos|hcd", f"{P}/PXD022992/*.raw"),
    ("pxd023038_fusion_dia", "wide", "Orbitrap Fusion|hcd", f"{P}/PXD023038/*DIA*.raw"),
    ("ipf_u2os_qe_phos", "wide", "Q Exactive HF|hcd", f"{O}/ipf-u2os-20261208/raw/*.raw"),
    ("lfqbench_ttof6600", "wide", "TripleTOF 6600|beam_cid", "/nfs/research/juan/singj/pr654/sciex/PXD002952/mzml/*.mzML"),
    ("ipf_synth_ttof", "wide", "TripleTOF 5600|beam_cid", f"{O}/ipf-synth-20261208/mzml/*.mzML"),
    ("pb_d8_swath_plasma", "wide", "TripleTOF 5600|beam_cid", f"{O}/pridebench-20261130/data/D8_mzml/*.mzML*"),
    ("pxd004701_swath_pct", "wide", "TripleTOF 5600|beam_cid", "/hps/nobackup/juan/pride/reanalysis/nxf_work/PXD004701/*/*/*.mzML"),
    ("pb_d10_zenotof", "wide", "ZenoTOF 7600|beam_cid", f"{O}/pridebench-20261130/data/D10/*.wiff"),
    ("ci_diapasef", "wide", "timsTOF Pro|beam_cid", f"{O}/ci-benchmark/data/diapasef/*.d"),
    ("pb_d6_timstof_lowinput", "wide", "unknown", f"{O}/pridebench-20261130/data/D6/*/*.d"),
]

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for group, role, inst, pattern in GROUPS:
    files = sorted(glob.glob(pattern))[:n]
    if not files:
        print(f"# {group}: no files for {pattern}", file=sys.stderr)
    for f in files:
        stem = os.path.basename(f).split(".")[0]
        print(f"{group}__{stem}\t{group}\t{role}\t{inst}\t{f}")
