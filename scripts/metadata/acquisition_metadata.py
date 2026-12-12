#!/usr/bin/env python3
"""Structured acquisition metadata for ReDeeM foundation-model training data.

Replaces free-text instrument names with structured, evidence-backed fields per raw file:

    instrument_model (PSI-MS name), psi_ms, vendor, series, ms2_analyzer, activation,
    mobility, faims, nce, nce_unit, acquisition

each with the evidence source and a confidence level, so training can use coarse fields
(vendor/series/analyzer/activation) when the exact model is unknown or ambiguous.

Evidence, strongest first:
  1. SDRF rows (comment[instrument], comment[dissociation method], comment[collision energy],
     comment[ms2 mass analyzer], comment[proteomics data acquisition method]) per data file.
  2. Per-row engine/derived columns of the PRIDE training views (instrument, fragmentation, nce,
     acquisition) aggregated per raw file (MaxQuant msms.txt fragmentation is per scan).
  3. Raw file name tokens (QE, HFX, Lumos, Exploris, Astral, timsTOF .d, ...), accepted only when
     consistent with the PRIDE project instrument list.
  4. PRIDE project metadata (instrument CV list) and protocol text (NCE, activation, FAIMS).
  5. Ontology defaults for the resolved model/series (activation, analyzer, mobility).

usage:
  acquisition_metadata.py resolve NAME...                       # canonicalize instrument names
  acquisition_metadata.py survey --pride-root DIR --roles TSV --out DIR [--workers N] [--no-fragments]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ONTOLOGY_TSV = HERE / "instrument_ontology.tsv"
MISSING = {"", "na", "n/a", "nan", "none", "not available", "not applicable", "unknown", "null"}
VENDOR_PATTERNS = [
    (re.compile(r"\b(thermo|finnigan)\b"), "thermo"),
    (re.compile(r"\b(sciex|ab sciex|applied biosystems)\b"), "sciex"),
    (re.compile(r"\bbruker\b"), "bruker"),
    (re.compile(r"\bwaters\b"), "waters"),
    (re.compile(r"\bagilent\b"), "agilent"),
]
# Thermo lines without a linear ion trap: only beam-type (HCD) activation exists.
ORBITRAP_ONLY_SERIES = {"q_exactive", "exactive", "exploris", "astral"}
# Ion-trap/Orbitrap hybrids whose default MS2 analyzer depends on the activation.
HYBRID_ORBITRAP_SERIES = {"ltq_orbitrap", "tribrid"}
# PSI-MS terms that name an instrument line rather than one model; resolved at series level.
GENERIC_MODELS = {"Bruker Daltonics timsTOF series"}


def normalize(name: str) -> str:
    """Lowercase, strip SDRF key=value wrappers, punctuation/underscores -> space."""
    text = name or ""
    m = re.search(r"NT=([^;]+)", text)
    if m:
        text = m.group(1)
    text = text.lower().replace("+", " plus ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\bplus\b", "+", text)
    return re.sub(r"\s+", " ", text).replace(" +", "+").strip()


def is_missing(value) -> bool:
    return value is None or normalize(str(value)) in MISSING or str(value).strip().lower() in MISSING


@dataclass(frozen=True)
class Model:
    model: str
    psi_ms: str
    vendor: str
    series: str
    ms2_analyzer: str
    activation: str
    mobility: str


@dataclass
class Resolution:
    """Instrument name resolution. model is None when only the series/vendor is known."""

    model: Model | None = None
    series: str = ""
    vendor: str = ""
    candidates: tuple[str, ...] = ()
    how: str = "unresolved"

    @property
    def resolved(self) -> bool:
        return self.model is not None or bool(self.series) or bool(self.vendor)


class Ontology:
    def __init__(self, path: Path = ONTOLOGY_TSV):
        self.models: dict[str, Model] = {}
        self.aliases: list[tuple[re.Pattern, Model, int]] = []
        with open(path, encoding="utf-8") as fh:
            rows = [l for l in fh if not l.startswith("#") and l.strip()]
        reader = csv.DictReader(rows, delimiter="\t")
        for r in reader:
            m = Model(r["model"], r["psi_ms"], r["vendor"], r["series"], r["ms2_analyzer"],
                      r["activation"], r["mobility"])
            if m.model in self.models:
                raise ValueError(f"duplicate model {m.model}")
            self.models[m.model] = m
            for alias in [re.escape(normalize(m.model))] + [a for a in r["aliases"].split("|") if a]:
                self.aliases.append((re.compile(rf"^(?:{alias})$"), m, len(alias)))
        self.by_series: dict[str, list[Model]] = defaultdict(list)
        for m in self.models.values():
            self.by_series[m.series].append(m)

    def series_attrs(self, series: str) -> dict[str, str]:
        """Attributes shared by every model of a series ('' when they differ)."""
        models = self.by_series.get(series, [])
        out = {}
        for key in ("vendor", "ms2_analyzer", "activation", "mobility"):
            values = {getattr(m, key) for m in models}
            out[key] = values.pop() if len(values) == 1 else ""
        return out

    def _match_one(self, name: str) -> Model | None:
        norm = normalize(name)
        if not norm:
            return None
        best = None
        for pattern, model, weight in self.aliases:
            if pattern.match(norm) and (best is None or weight > best[1]):
                best = (model, weight)
        return best[0] if best else None

    def resolve(self, name: str) -> Resolution:
        if is_missing(name):
            return Resolution()
        exact = self._match_one(name)
        if exact and exact.model in GENERIC_MODELS:
            return Resolution(None, exact.series, exact.vendor, (), "generic_series")
        if exact:
            return Resolution(exact, exact.series, exact.vendor, (exact.model,), "exact")
        parts = [p for p in re.split(r"\s*[/;,|]\s*|\s+and\s+", re.sub(r"NT=|AC=[^;]*", "", name)) if p.strip()]
        if len(parts) > 1:
            return self.combine([self.resolve(p) for p in parts], how="split")
        norm = normalize(name)
        for pattern, vendor in VENDOR_PATTERNS:
            if pattern.search(norm):
                series = "timstof" if "timstof" in norm else ""
                return Resolution(None, series, vendor, (), "vendor_generic")
        return Resolution(how="unresolved")

    def combine(self, resolutions: list[Resolution], how: str) -> Resolution:
        """Most specific common resolution of several candidates (same model > same series > vendor)."""
        rs = [r for r in resolutions if r.resolved]
        if not rs:
            return Resolution(how="unresolved")
        cands = tuple(sorted({c for r in rs for c in (r.candidates or ())}))
        models = {r.model.model for r in rs if r.model}
        if len(models) == 1 and all(r.model for r in rs):
            m = rs[0].model
            return Resolution(m, m.series, m.vendor, cands, how)
        series = {r.series for r in rs}
        vendors = {r.vendor for r in rs}
        if len(series) == 1 and "" not in series:
            s = series.pop()
            return Resolution(None, s, vendors.pop() if len(vendors) == 1 else "", cands, how + ":series")
        if len(vendors) == 1 and "" not in vendors:
            return Resolution(None, "", vendors.pop(), cands, how + ":vendor")
        return Resolution(None, "", "", cands, how + ":ambiguous")


# ------------------------------------------------------------------ raw file name hints
FILENAME_RULES = [  # (regex on lowercase stem with separators kept, model or series:<name>)
    (r"(?:^|[^a-z])(?:qe[-_ ]?hf[-_ ]?x|hf[-_]?x|qehfx)(?:[^a-z]|$)", "Q Exactive HF-X"),
    (r"(?:^|[^a-z])(?:qe[-_ ]?hf|qehf)(?:[^a-z]|$)", "Q Exactive HF"),
    (r"(?:^|[^a-z])(?:qe[-_ ]?plus|qep)(?:[^a-z]|$)", "Q Exactive Plus"),
    (r"(?:^|[^a-z])(?:exq\d*|qe\d*|qexactive)(?:[^a-z]|$)", "series:q_exactive"),
    (r"lumos", "Orbitrap Fusion Lumos"),
    (r"eclipse", "Orbitrap Eclipse"),
    (r"ascend", "Orbitrap Ascend"),
    (r"astral", "Orbitrap Astral"),
    (r"exploris[-_ ]?480|(?:^|[^a-z0-9])e480(?:[^0-9]|$)", "Orbitrap Exploris 480"),
    (r"exploris|(?:^|[^a-z])expl\d*(?:[^a-z]|$)", "series:exploris"),
    (r"fusion", "series:tribrid"),
    (r"(?:^|[^a-z])elite(?:[^a-z]|$)", "Orbitrap Elite"),
    (r"velos[-_ ]?pro", "Orbitrap Velos Pro"),
    (r"velos", "LTQ Orbitrap Velos"),
    (r"timstof|tims[-_]?tof|(?:^|[^a-z])tims\d|\.d$|pasef", "series:timstof"),
    (r"zenotof|zeno|(?:^|[^0-9])7600(?:[^0-9]|$)", "series:zenotof"),
    (r"(?:^|[^0-9])6600(?:[^0-9]|$)", "series:tripletof"),
    (r"tripletof|ttof", "series:tripletof"),
]


def filename_hint(ontology: Ontology, raw: str) -> Resolution:
    stem = (raw or "").lower()
    for pattern, target in FILENAME_RULES:
        if re.search(pattern, stem):
            if target.startswith("series:"):
                s = target.split(":", 1)[1]
                return Resolution(None, s, ontology.series_attrs(s)["vendor"], (), "filename:series")
            m = ontology.models[target]
            return Resolution(m, m.series, m.vendor, (m.model,), "filename")
    return Resolution()


def consistent(hint: Resolution, project: list[Resolution]) -> bool:
    """A filename hint is used only if it agrees with at least one PRIDE project instrument.

    Vendor-only project entries (e.g. 'SCIEX instrument model') accept hints from that vendor."""
    if not project:
        return True
    for p in project:
        if hint.model and p.model and hint.model.model == p.model.model:
            return True
        if hint.series and p.series and hint.series == p.series:
            return True
        if not p.model and not p.series and p.vendor and hint.vendor == p.vendor:
            return True
    return False


def refine(hint: Resolution, project: list[Resolution], mentioned: list[Resolution] = ()) -> Resolution:
    """Series-level hint + exactly one project/protocol-mentioned model in that series -> that model."""
    if hint.model or not hint.series:
        return hint
    inside = {p.model.model: p for p in list(project) + list(mentioned) if p.model and p.series == hint.series}
    if len(inside) == 1:
        p = next(iter(inside.values()))
        return Resolution(p.model, p.series, p.vendor, p.candidates, hint.how + "+project")
    return hint


# ------------------------------------------------------------------ activation / NCE / acquisition
def normalize_activation(value: str, ms2_analyzer: str = "") -> str:
    """SDRF/engine activation -> hcd | beam_cid | resonance_cid | cid | etd | ethcd | etcid | ecd | uvpd."""
    if is_missing(value):
        return ""
    v = normalize(value)
    if "ethcd" in v or "electron transfer higher energy" in v:
        return "ethcd"
    if "etcid" in v or "etcad" in v:
        return "etcid"
    if "etd" in v or "electron transfer" in v:
        return "etd"
    if "ecd" == v or "electron capture" in v:
        return "ecd"
    if "uvpd" in v or "photodissociation" in v:
        return "uvpd"
    if "hcd" in v or "higher energy" in v or "beam type" in v or v == "ms 1000422":
        return "hcd"
    if "cid" in v or "collision induced" in v or "cad" == v or "collisionally activated" in v:
        if ms2_analyzer == "tof":
            return "beam_cid"
        if ms2_analyzer == "ion_trap":
            return "resonance_cid"
        return "cid"
    return ""


def resolve_cid(activation: str, ms2_analyzer: str, vendor: str = "") -> str:
    """Plain 'CID' -> beam_cid on TOF instruments; resonance_cid on Thermo (ion-trap CID; Orbitrap-only
    Thermo instruments have no CID mode, so CID there always means the linear trap)."""
    if activation != "cid":
        return activation
    if ms2_analyzer == "tof":
        return "beam_cid"
    if ms2_analyzer == "ion_trap" or vendor == "thermo":
        return "resonance_cid"
    return "cid"


NCE_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)")
# SDRF ontology annotations ('AC=UO:0000266', 'MS:1000045'): carry units, never values.
CV_ANNOTATION_RE = re.compile(r"\b(?:AC|CV)\s*=\s*[^;]*|\b[A-Z]{2,}:\d+", re.I)


def parse_nce(value: str) -> tuple[str, str]:
    """'25 NCE' -> ('25','nce'); '25;30;35' -> ('25;30;35','nce'); '35 eV' -> ('35','ev').

    SDRF key=value annotations are honoured: 'NT=30 eV;AC=UO:0000266' -> ('30','ev')."""
    if is_missing(value):
        return "", ""
    text = str(value)
    is_ev = re.search(r"\bev\b|electronvolt|uo:0000266", text.lower())
    unit = "ev" if is_ev else "nce"
    values = re.sub(r"\bNT\s*=", " ", CV_ANNOTATION_RE.sub(" ", text), flags=re.I)
    numbers = [n for n in NCE_RE.findall(values) if 5 <= float(n) <= 200]
    if not numbers:
        return "", ""
    return ";".join(dict.fromkeys(numbers)), unit


def normalize_acquisition(value: str) -> str:
    if is_missing(value):
        return ""
    v = normalize(value)
    if "pasef" in v and "dia" in v:
        return "diaPASEF"
    if "pasef" in v:
        return "ddaPASEF"
    if "data independent" in v or re.search(r"\b(dia|swath|ndia)\b", v):
        return "DIA"
    if "data dependent" in v or re.search(r"\bdda\b", v):
        return "DDA"
    if "parallel reaction" in v or "prm" in v.split():
        return "PRM"
    return ""


PROTOCOL_NCE_RE = re.compile(
    r"(normali[sz]ed collision energ(?:y|ies)|\bnce\b|hcd collision energy|collision energy)"
    r"[^.;]{0,60}?(\d{2}(?:\.\d)?(?:\s*(?:%|,|and|/|-)\s*\d{2}(?:\.\d)?)*)(\s*(?:%|e\s?v\b)?)", re.I)
PROTOCOL_NCE_BEFORE_RE = re.compile(r"(\d{2}(?:\.\d)?)\s*%?\s*(?:nce|normali[sz]ed collision energy)", re.I)


def protocol_evidence(text: str, ontology: Ontology) -> dict:
    """NCE values, activation words, FAIMS and instrument models mentioned in free text.

    Collision energies count as NCE only when the text says so (normalized / NCE / %); values
    stated in eV go to `energy_ev`; a bare 'collision energy of 30' is ambiguous and dropped."""
    text = text or ""
    low = text.lower()
    nces, evs, unitless = [], [], []
    for m in PROTOCOL_NCE_RE.finditer(text):
        values = [n for n in re.findall(r"\d{2}(?:\.\d)?", m.group(2)) if 10 <= float(n) <= 60]
        stated = (m.group(2) + m.group(3)).lower()
        if re.search(r"e\s?v\b", stated):
            evs += values
        elif "normali" in m.group(1).lower() or "nce" in m.group(1).lower() or "%" in stated:
            nces += values
        else:
            unitless += values
    for m in PROTOCOL_NCE_BEFORE_RE.finditer(text):
        if 10 <= float(m.group(1)) <= 60:
            nces.append(m.group(1))
    acts = Counter()
    for word, act in (("ethcd", "ethcd"), ("etd", "etd"), ("hcd", "hcd"), ("higher-energy", "hcd"),
                      ("higher energy collision", "hcd"), ("cid", "cid"), ("collision-induced", "cid"),
                      ("collision induced", "cid")):
        n = len(re.findall(rf"\b{re.escape(word)}\b", low))
        if n:
            acts[act] += n
    if acts.get("ethcd"):
        acts["etd"] -= min(acts["etd"], acts["ethcd"])  # 'EThcD' also matched 'etd'? no, but guard
    models = set()
    norm = " " + normalize(text) + " "
    for model in ontology.models.values():
        alias = normalize(model.model)
        if len(alias) >= 6 and f" {alias} " in norm:
            models.add(model.model)
    # Drop a model whose name is contained in a longer mentioned model name.
    models = {m for m in models if not any(m != o and normalize(m) in normalize(o) for o in models)}
    return {
        "nce": ";".join(dict.fromkeys(nces)),
        "energy_ev": ";".join(dict.fromkeys(evs)),
        # No unit in the text; resolve_run reads these as NCE only on Thermo Orbitrap/Astral
        # analyzers, whose acquisition software sets HCD energy as NCE.
        "energy_unitless": ";".join(dict.fromkeys(unitless)),
        "activation": [a for a, n in acts.most_common() if n > 0],
        "faims": bool(re.search(r"\bfaims\b", low)),
        "models": sorted(models),
    }


# ------------------------------------------------------------------ per-accession survey
def stem(path: str) -> str:
    base = basename(path)
    return re.sub(r"\.(raw|d|wiff2?|mzml|mzxml|mgf|tdf|zip|gz)$", "", base, flags=re.I).lower()


def basename(path: str) -> str:
    """Raw file name with directories and '#scan=' removed, extension kept (for name hints)."""
    base = re.split(r"[\\/]", (path or "").strip())[-1]
    return re.sub(r"#scan=.*$", "", base)


def faims_from_mobility_text(value: str) -> bool:
    """A generic SDRF ion-mobility value names FAIMS only when it says so (not TIMS/TWIMS/DTIMS)."""
    v = normalize(value)
    return bool(v) and bool(re.search(r"\bfaims\b|high field asymmetric|compensation voltage", v))


def read_sdrf(paths: list[Path]) -> dict[str, dict]:
    runs = {}
    keys = {
        "instrument": ("comment[instrument]",),
        "activation": ("comment[dissociation method]", "comment[fragmentation method]"),
        "nce": ("comment[collision energy]",),
        "ms2_analyzer": ("comment[ms2 mass analyzer]",),
        "acquisition": ("comment[proteomics data acquisition method]",),
        "faims_cv": ("comment[faims compensation voltage]", "comment[compensation voltage]"),
        "ion_mobility": ("comment[ion mobility]",),
    }
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace", newline="") as fh:
                r = csv.reader(fh, delimiter="\t")
                hdr = [h.strip().lower() for h in next(r)]
                if "comment[data file]" not in hdr:
                    continue
                fi = hdr.index("comment[data file]")
                idx = {k: next((hdr.index(n) for n in names if n in hdr), None) for k, names in keys.items()}
                for row in r:
                    if len(row) <= fi or not row[fi].strip():
                        continue
                    rec = runs.setdefault(stem(row[fi]), {"sdrf_file": path.name,
                                                         "raw_name": basename(row[fi])})
                    for k, i in idx.items():
                        if i is not None and i < len(row) and not is_missing(row[i]) and not rec.get(k):
                            rec[k] = row[i].strip()
        except (OSError, StopIteration, ValueError):
            continue
    return runs


def column_counts(path: Path, columns: list[str], key: str = "raw_file",
                  names: dict[str, str] | None = None) -> dict[str, Counter]:
    """Per-key Counter of tuples of `columns` from a gzip TSV, streamed through zcat|awk.

    `names`, when given, receives the original raw file name (extension kept) per key. Raises
    when decompression or counting fails, so a truncated table never yields partial counts."""
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    wanted = [key] + columns
    if any(c not in header for c in wanted):
        wanted = [c for c in wanted if c in header]
        if key not in wanted:
            return {}
    # awk keeps one counter per distinct tuple (in `wanted` order), so multi-GB tables stream in
    # constant memory. Note `cut -f` would reorder fields to file order.
    tuple_expr = ' "\\t" '.join(f"${header.index(c) + 1}" for c in wanted)
    program = ("BEGIN{FS=OFS=\"\\t\"} NR>1 {sub(/\\r$/, \"\"); c[" + tuple_expr +
               "]++} END{for (k in c) print c[k], k}")
    unzip = subprocess.Popen(["gzip", "-dc", "--", str(path)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
    proc = subprocess.Popen(["awk", program], stdin=unzip.stdout, stdout=subprocess.PIPE,
                            text=True, errors="replace")
    unzip.stdout.close()  # awk owns the pipe; gzip gets SIGPIPE if awk exits early
    out: dict[str, Counter] = defaultdict(Counter)
    with proc.stdout:
        lines = list(proc.stdout)
    awk_status = proc.wait()
    unzip_error = unzip.stderr.read().decode(errors="replace").strip()
    unzip.stderr.close()
    unzip_status = unzip.wait()
    if unzip_status != 0 or awk_status != 0:
        raise RuntimeError(f"reading {path} failed (gzip={unzip_status}, awk={awk_status}): {unzip_error}")
    for line in lines:
        line = line.rstrip("\n")
        m = re.match(r"(\d+)\t(.*)$", line)
        if not m:
            continue
        parts = m.group(2).split("\t")
        parts += [""] * (len(wanted) - len(parts))
        rec = dict(zip(wanted, parts))
        run = stem(rec[key])
        out[run][tuple(rec.get(c, "") for c in columns)] += int(m.group(1))
        if names is not None and run:
            names.setdefault(run, basename(rec[key]))
    return out


def majority(counter: Counter, index: int) -> tuple[str, float]:
    tally = Counter()
    for k, n in counter.items():
        v = k[index].strip()
        if not is_missing(v):
            tally[v] += n
    if not tally:
        return "", 0.0
    value, n = tally.most_common(1)[0]
    return value, n / sum(tally.values())


OUT_COLUMNS = [
    "accession", "role", "raw_file", "rows", "fragment_rows", "instrument_model", "psi_ms", "vendor", "series",
    "ms2_analyzer", "ms2_analyzer_source",
    "activation", "mobility", "faims", "nce", "nce_unit", "acquisition",
    "instrument_source", "instrument_confidence", "activation_source", "activation_confidence",
    "nce_source", "acquisition_source", "instrument_candidates", "evidence",
]
DERIVED_COLUMNS = ["instrument", "acquisition", "fragmentation", "nce"]  # tuple layout of column_counts


def survey_accession(args) -> tuple[list[dict], dict]:
    accession, role, roles_row, root, with_fragments = args
    ontology = Ontology()
    d = Path(root) / accession
    meta = {}
    if (d / "metadata.json").exists():
        try:
            meta = json.loads((d / "metadata.json").read_text())
        except json.JSONDecodeError:
            meta = {}
    project_names = [i.get("name", "") for i in (meta.get("instruments") or []) if isinstance(i, dict)]
    if not project_names and roles_row.get("instruments"):
        project_names = [p.strip() for p in roles_row["instruments"].split(";") if p.strip()]
    project = [r for r in (ontology.resolve(n) for n in project_names) if r.resolved]
    project_all = ontology.combine(project, "project") if project else Resolution()
    text = " ".join(str(meta.get(k, "")) for k in ("sampleProcessingProtocol", "dataProcessingProtocol", "projectDescription"))
    proto = protocol_evidence(text, ontology)
    sdrf = read_sdrf(sorted((d / "reports").glob("*sdrf*"))) if (d / "reports").exists() else {}
    raw_names = {raw: rec["raw_name"] for raw, rec in sdrf.items() if rec.get("raw_name")}
    prec = column_counts(d / "derived" / "training_precursors.tsv.gz", DERIVED_COLUMNS, names=raw_names)
    frag = (column_counts(d / "derived" / "training_fragments.tsv.gz", DERIVED_COLUMNS, names=raw_names)
            if with_fragments else {})
    raws = sorted(set(prec) | set(frag) | set(sdrf))
    summary = {
        "accession": accession, "role": role, "project_instruments": project_names,
        "project_resolution": project_all.model.model if project_all.model else (project_all.series or project_all.vendor),
        "protocol": proto, "sdrf_runs": len(sdrf), "derived_raw_files": len(set(prec) | set(frag)),
        "roles_acquisition": roles_row.get("acquisition", ""),
    }
    # An SDRF that gives every run the same instrument while PRIDE lists several distinct models is
    # often a copy of the first project instrument; such SDRF values may be overridden by file names.
    sdrf_instruments = {normalize(r.get("instrument", "")) for r in sdrf.values()}
    project_models = {p.model.model for p in project if p.model}
    sdrf_suspect = len(sdrf_instruments) == 1 and len(project_models) > 1
    summary["sdrf_uniform_instrument_suspect"] = sdrf_suspect
    rows = []
    for raw in raws or [""]:
        rows.append(resolve_run(ontology, accession, role, raw, sdrf.get(raw, {}), prec.get(raw, Counter()),
                                frag.get(raw, Counter()), project, project_all, proto, roles_row, sdrf_suspect,
                                raw_name=raw_names.get(raw, raw)))
    return rows, summary


def same_instrument(a: Resolution, b: Resolution) -> bool:
    if a.model and b.model:
        return a.model.model == b.model.model
    return bool(a.series) and a.series == b.series


def resolve_run(ontology, accession, role, raw, sd, prec, frag, project, project_all, proto, roles_row,
                sdrf_suspect=False, raw_name=None) -> dict:
    """`raw` is the join key (lowercase stem); `raw_name` keeps the extension (e.g. '.d') for hints."""
    ev = []
    res, inst_src, inst_conf = Resolution(), "", ""
    if sd.get("instrument"):
        r = ontology.resolve(sd["instrument"])
        ev.append(f"sdrf_instrument={sd['instrument']}")
        if r.resolved:
            res, inst_src, inst_conf = r, "sdrf", "medium" if sdrf_suspect else "high"
    derived_inst, share = majority(prec + frag, 0)
    if derived_inst:
        ev.append(f"derived_instrument={derived_inst}({share:.2f})")
    mentioned = [m for m in (ontology.resolve(n) for n in proto["models"]) if m.resolved]
    hint = refine(filename_hint(ontology, raw_name or raw), project, mentioned) if raw else Resolution()
    if hint.resolved:
        ev.append(f"filename={hint.model.model if hint.model else hint.series}")
    if (sdrf_suspect and inst_src == "sdrf" and hint.resolved and project
            and consistent(hint, project) and not same_instrument(hint, res)):
        ev.append("conflict=filename_vs_uniform_sdrf")
        res, inst_src, inst_conf = hint, "filename_over_sdrf", "medium" if hint.model else "low"
    if not res.model:
        r = ontology.resolve(derived_inst) if derived_inst else Resolution()
        if r.model:
            res, inst_src, inst_conf = r, "derived", "medium"
    if not res.model and hint.resolved and consistent(hint, project):
        if hint.model or not res.resolved:
            res, inst_src, inst_conf = hint, hint.how, "medium" if hint.model else "low"
    elif (inst_src == "derived" and hint.resolved and hint.series and res.series
          and hint.series != res.series and (hint.model or hint.series in ("q_exactive", "timstof"))):
        # Reanalysis projects copy their own instrument list onto every row; a raw file name naming
        # a different instrument line (EXQ1, Elite, Velos, Lumos, timsTOF .d) is stronger evidence.
        ev.append("conflict=filename_vs_project_instrument")
        res, inst_src, inst_conf = hint, "filename_over_project", "medium" if hint.model else "low"
    if not res.model and len({p.model.model for p in project if p.model}) == 1 and len(project) == 1:
        res, inst_src, inst_conf = project[0], "project_single", "medium"
    if not res.model and project_all.resolved and not res.resolved:
        res, inst_src, inst_conf = project_all, project_all.how, "low"
    if not res.model and mentioned:
        if project:
            mentioned = [m for m in mentioned if consistent(m, project)]
        if (len(mentioned) == 1 and mentioned[0].model and not res.model
                and (not res.series or mentioned[0].model.series == res.series)):
            # The protocol names one model of the series already known (e.g. timsTOF .d + 'timsTOF SCP').
            res, inst_src, inst_conf = mentioned[0], inst_src + "+protocol_text" if inst_src else "protocol_text", "low"
    model = res.model
    series = res.series or (model.series if model else "")
    attrs = ontology.series_attrs(series) if series else {}
    vendor = (model.vendor if model else "") or res.vendor or attrs.get("vendor", "")
    analyzer = (model.ms2_analyzer if model else "") or attrs.get("ms2_analyzer", "")
    sd_analyzer = normalize(sd.get("ms2_analyzer", ""))
    analyzer_src = ""
    if sd_analyzer:
        ev.append(f"sdrf_ms2_analyzer={sd['ms2_analyzer']}")
        for key, val in (("orbitrap", "orbitrap"), ("astral", "astral"), ("ion trap", "ion_trap"),
                         ("linear trap", "ion_trap"), ("time of flight", "tof"), ("tof", "tof")):
            if key in sd_analyzer:
                analyzer = "astral" if analyzer == "astral" and val == "orbitrap" else val
                analyzer_src = "sdrf"
                break
    # Activation.
    act, act_src, act_conf = "", "", ""
    if sd.get("activation"):
        act = normalize_activation(sd["activation"], analyzer)
        ev.append(f"sdrf_activation={sd['activation']}")
        if act:
            act_src, act_conf = "sdrf", "high"
    # Fragment tables carry per-spectrum activation; they come first when present.
    frag_act, frag_share = majority(frag if majority(frag, 2)[0] else prec, 2)
    if frag_act:
        ev.append(f"derived_fragmentation={frag_act}({frag_share:.2f})")
    if not act and frag_act:
        act = normalize_activation(frag_act, analyzer)
        if act:
            act_src, act_conf = "derived", "high" if frag_share > 0.95 else "medium"
    if not act and len(proto["activation"]) == 1:
        act, act_src, act_conf = resolve_cid(proto["activation"][0], analyzer, vendor), "protocol_text", "low"
    default_act = (model.activation if model else "") or attrs.get("activation", "")
    if not act and default_act:
        act, act_src, act_conf = default_act, "ontology_default", "low"
    act = resolve_cid(act, analyzer, vendor)
    if series in ORBITRAP_ONLY_SERIES and act in ("cid", "resonance_cid"):
        # These instruments have no ion trap; engine 'CID' labels are HCD spectra.
        ev.append("activation_relabel=cid->hcd")
        act = "hcd"
    if analyzer == "tof" and act == "hcd":
        act = "beam_cid"  # engines label Q-TOF/timsTOF collision-cell spectra 'HCD'; same physics
    # NCE.
    nce, unit, nce_src = "", "", ""
    if sd.get("nce"):
        nce, unit = parse_nce(sd["nce"])
        ev.append(f"sdrf_nce={sd['nce']}")
        nce_src = "sdrf" if nce else ""
    derived_nce, _ = majority(frag + prec, 3)
    if not nce and derived_nce:
        nce, unit = parse_nce(derived_nce)
        nce_src = "derived" if nce else ""
    if not nce and proto["nce"] and (analyzer in ("orbitrap", "astral", "ion_trap") or not analyzer):
        nce, unit, nce_src = proto["nce"], "nce", "protocol_text"  # explicitly normalized in the text
    if not nce and proto.get("energy_ev"):
        nce, unit, nce_src = proto["energy_ev"], "ev", "protocol_text"
    if (not nce and proto.get("energy_unitless") and vendor == "thermo"
            and analyzer in ("orbitrap", "astral") and act in ("hcd", "ethcd")):
        nce, unit, nce_src = proto["energy_unitless"], "nce", "protocol_text_thermo_hcd"
    # Acquisition.
    acq, acq_src = "", ""
    for value, src in ((sd.get("acquisition", ""), "sdrf"), (majority(prec + frag, 1)[0], "derived"),
                       (frag_act, "derived_fragmentation_column"),
                       (roles_row.get("acquisition", ""), "accession_roles")):
        a = normalize_acquisition(value)
        if a and "+" not in (value or "") and "+" not in a:
            acq, acq_src = a, src
            break
    if acq == "DIA" and (model and model.mobility == "tims" or series == "timstof"):
        acq = "diaPASEF"
    if acq == "DDA" and (model and model.mobility == "tims" or series == "timstof"):
        acq = "ddaPASEF"
    mobility = (model.mobility if model else "") or attrs.get("mobility", "")
    sdrf_faims = bool(sd.get("faims_cv")) or faims_from_mobility_text(sd.get("ion_mobility", ""))
    if sd.get("ion_mobility"):
        ev.append(f"sdrf_ion_mobility={sd['ion_mobility']}")
    faims = "yes" if sdrf_faims or (proto["faims"] and analyzer in ("orbitrap", "astral")) else ""
    if faims and not sdrf_faims:
        faims = "possible"  # protocol mentions FAIMS; not run-specific
    return {
        "accession": accession, "role": role, "raw_file": raw, "rows": sum(prec.values()),
        "fragment_rows": sum(frag.values()),
        "instrument_model": model.model if model else "", "psi_ms": model.psi_ms if model else "",
        "vendor": vendor, "series": series, "ms2_analyzer": analyzer, "ms2_analyzer_source": analyzer_src,
        "activation": act, "mobility": mobility,
        "faims": faims, "nce": nce, "nce_unit": unit, "acquisition": acq,
        "instrument_source": inst_src, "instrument_confidence": inst_conf,
        "activation_source": act_src, "activation_confidence": act_conf, "nce_source": nce_src,
        "acquisition_source": acq_src, "instrument_candidates": ";".join(res.candidates),
        "evidence": "; ".join(ev),
    }


def read_roles(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def cmd_survey(a) -> int:
    roles = read_roles(Path(a.roles))
    if a.accessions:
        keep = set(a.accessions.split(","))
        roles = [r for r in roles if r["accession"] in keep]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(r["accession"], r["role"], r, a.pride_root, not a.no_fragments) for r in roles]
    all_rows, summaries = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for rows, summary in pool.map(survey_accession, jobs):
            all_rows += rows
            summaries.append(summary)
            print(f"{summary['accession']}: raw_files={len(rows)} sdrf_runs={summary['sdrf_runs']} "
                  f"project={summary['project_instruments']}", flush=True)
    with open(out / "run_acquisition_metadata.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, OUT_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    (out / "accession_summary.json").write_text(json.dumps(summaries, indent=1))
    write_accession_table(all_rows, out / "accession_acquisition_metadata.tsv")
    print("ACQUISITION_SURVEY=COMPLETE")
    return 0


def write_accession_table(rows: list[dict], path: Path) -> None:
    by = defaultdict(list)
    for r in rows:
        by[r["accession"]].append(r)
    cols = ["accession", "role", "raw_files", "rows", "models", "series", "vendors", "ms2_analyzers",
            "activations", "nce", "acquisition", "faims", "model_resolved_share", "instrument_sources"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for acc, rs in sorted(by.items()):
            weight = lambda r: max(int(r["rows"] or 0), 1)  # noqa: E731
            total = sum(weight(r) for r in rs)

            def tally(key):
                c = Counter()
                for r in rs:
                    c[r[key] or "?"] += weight(r)
                return ";".join(f"{k}:{v / total:.2f}" for k, v in c.most_common())
            resolved = sum(weight(r) for r in rs if r["instrument_model"]) / total
            fh.write("\t".join([acc, rs[0]["role"], str(len(rs)), str(sum(int(r["rows"] or 0) for r in rs)),
                                tally("instrument_model"), tally("series"), tally("vendor"), tally("ms2_analyzer"),
                                tally("activation"), tally("nce"), tally("acquisition"), tally("faims"),
                                f"{resolved:.2f}", tally("instrument_source")]) + "\n")


# ------------------------------------------------------------------ training-context export
CATEGORICAL_FIELDS = ["instrument_model", "series", "vendor", "ms2_analyzer", "activation", "mobility",
                      "faims", "acquisition"]
CONTEXT_COLUMNS = ["key", "accession", "context_key"] + CATEGORICAL_FIELDS + [
    "nce", "nce_stepped", "collision_energy_ev", "instrument_confidence", "rows"]
FIXED_VOCAB = {  # id 0 is always 'unknown'; append-only so ids stay stable across corpus versions
    "ms2_analyzer": ["orbitrap", "astral", "ion_trap", "tof"],
    "activation": ["hcd", "beam_cid", "resonance_cid", "cid", "etd", "ethcd", "etcid", "ecd", "uvpd"],
    "mobility": ["none", "tims", "twims", "dtims"],
    "faims": ["yes", "possible"],
    "acquisition": ["DDA", "DIA", "ddaPASEF", "diaPASEF", "PRM"],
    "vendor": ["thermo", "bruker", "sciex", "waters", "agilent"],
}
ACCESSION_RE = re.compile(r"pxd\d{6}", re.I)


def build_vocab(ontology: Ontology) -> dict[str, list[str]]:
    """Deterministic vocabularies: ontology order for models/series, fixed lists otherwise."""
    vocab = {k: ["unknown"] + v for k, v in FIXED_VOCAB.items()}
    vocab["instrument_model"] = ["unknown"] + [m for m in ontology.models if m not in GENERIC_MODELS]
    vocab["series"] = ["unknown"] + list(dict.fromkeys(m.series for m in ontology.models.values()))
    return vocab


# Model-facing instrument-context key: '<level>[|<activation>][|faims]' where level is a PSI-MS model
# name, 'series:<series>', 'vendor:<vendor>' or 'unknown'. A plain model name is a valid key, so
# inference callers can keep passing instrument names.
CONTEXT_COMPONENTS = ["instrument_model", "series", "vendor", "ms2_analyzer", "mobility", "activation", "faims"]
KEY_ACTIVATIONS = FIXED_VOCAB["activation"]


def level_attrs(ontology: Ontology, level: str) -> dict:
    """Component values implied by an instrument level."""
    if level in ontology.models:
        m = ontology.models[level]
        return {"instrument_model": m.model, "series": m.series, "vendor": m.vendor,
                "ms2_analyzer": m.ms2_analyzer, "mobility": m.mobility}
    if level.startswith("series:"):
        s = level.split(":", 1)[1]
        attrs = ontology.series_attrs(s)
        return {"instrument_model": "", "series": s, "vendor": attrs["vendor"],
                "ms2_analyzer": attrs["ms2_analyzer"], "mobility": attrs["mobility"]}
    if level.startswith("vendor:"):
        return {"instrument_model": "", "series": "", "vendor": level.split(":", 1)[1],
                "ms2_analyzer": "", "mobility": ""}
    return {"instrument_model": "", "series": "", "vendor": "", "ms2_analyzer": "", "mobility": ""}


_ONTOLOGY: "Ontology | None" = None


def default_ontology() -> "Ontology":
    global _ONTOLOGY
    if _ONTOLOGY is None:
        _ONTOLOGY = Ontology()
    return _ONTOLOGY


# MS2 analyzers a hybrid ion-trap/Orbitrap can read out; a non-default one is part of the key.
ANALYZER_VARIANTS = ("orbitrap", "ion_trap")


def default_analyzer(ontology: "Ontology", level: str, activation: str) -> str:
    """MS2 analyzer implied by an instrument level and activation (the vocabulary's base rows)."""
    attrs = level_attrs(ontology, level)
    if attrs["series"] in HYBRID_ORBITRAP_SERIES and activation in ("hcd", "ethcd"):
        return "orbitrap"  # HCD/EThcD on hybrids is read in the Orbitrap
    return attrs["ms2_analyzer"]


def context_key(row: dict, ontology: "Ontology | None" = None) -> str:
    """'<level>[|<activation>][|ms2=<analyzer>][|faims]'. The analyzer part appears only on
    ion-trap/Orbitrap hybrids whose evidenced MS2 analyzer differs from the level's default."""
    if row.get("instrument_model"):
        level = row["instrument_model"]
    elif row.get("series"):
        level = f"series:{row['series']}"
    elif row.get("vendor"):
        level = f"vendor:{row['vendor']}"
    else:
        level = "unknown"
    key = level
    if row.get("activation"):
        key += f"|{row['activation']}"
    analyzer = row.get("ms2_analyzer", "")
    if (row.get("series") in HYBRID_ORBITRAP_SERIES and analyzer in ANALYZER_VARIANTS
            and not level.startswith(("vendor:", "unknown"))
            and analyzer != default_analyzer(ontology or default_ontology(), level, row.get("activation", ""))):
        key += f"|ms2={analyzer}"
    if row.get("faims") == "yes":
        key += "|faims"
    return key


def build_context_vocab(ontology: Ontology, vocab: dict[str, list[str]]) -> list[dict]:
    """Every (level, activation, faims) combination with component ids and a coarser parent id.

    Hybrid ion-trap/Orbitrap model and series levels also get rows for the non-default MS2
    analyzer, appended after the base rows so base ids stay stable across exports."""
    levels = ["unknown"] + [f"vendor:{v}" for v in vocab["vendor"][1:]] + \
        [f"series:{s}" for s in vocab["series"][1:]] + vocab["instrument_model"][1:]
    rows, ids = [], {}

    def add(level, act, faims, analyzer=None):
        attrs = dict(level_attrs(ontology, level), activation=act, faims=faims)
        attrs["ms2_analyzer"] = analyzer or default_analyzer(ontology, level, act)
        key = context_key(dict(attrs, instrument_model=level if level in ontology.models else ""), ontology)
        if key not in ids:
            ids[key] = len(rows)
            rows.append({"id": len(rows), "key": key, "level": level, **attrs})
    for level in levels:
        for act in [""] + KEY_ACTIVATIONS:
            for faims in ("", "yes"):
                add(level, act, faims)
    for level in levels:
        if level.startswith(("vendor:", "unknown")) or level_attrs(ontology, level)["series"] not in HYBRID_ORBITRAP_SERIES:
            continue
        for act in [""] + KEY_ACTIVATIONS:
            for faims in ("", "yes"):
                for analyzer in ANALYZER_VARIANTS:
                    add(level, act, faims, analyzer)
    for r in rows:
        if r["level"] in ontology.models:
            coarser = {"series": r["series"], "vendor": r["vendor"], "ms2_analyzer": r["ms2_analyzer"]}
        elif r["level"].startswith("series:"):
            coarser = {"vendor": r["vendor"]}
        else:
            coarser = {}
        parent = context_key(dict(coarser, activation=r["activation"], faims=r["faims"]), ontology)
        if r["level"] == "unknown":
            parent = "unknown"
        r["parent_id"] = ids[parent]
        for c in CONTEXT_COMPONENTS:
            r[f"{c}_id"] = vocab[c].index(r[c]) if r[c] else 0
        r["inference_id"] = r["id"]
        if not r["activation"] and r["level"] != "unknown":
            # Training rows always carry an activation (the ontology default when unreported),
            # so a bare instrument name at inference maps to its default-activation context.
            default = level_default_activation(ontology, r["level"])
            if default:
                key = context_key(dict(r, activation=default), ontology)
                r["inference_id"] = ids.get(key, r["id"])
    return rows


def level_default_activation(ontology: Ontology, level: str) -> str:
    if level in ontology.models:
        return ontology.models[level].activation
    if level.startswith("series:"):
        return ontology.series_attrs(level.split(":", 1)[1])["activation"]
    return ""


def nce_fields(row: dict) -> tuple[str, str, str]:
    """(nce mean for NCE units, stepped flag, eV values) from a survey row."""
    values = [float(v) for v in (row.get("nce") or "").split(";") if v]
    if not values:
        return "", "", ""
    if row.get("nce_unit") == "ev":
        return "", "", row["nce"]
    mean = sum(values) / len(values)
    return f"{mean:g}", "1" if len(values) > 1 else "0", ""


def context_row(key: str, accession: str, row: dict, rows: int) -> dict:
    row = settle_analyzer(row)
    nce, stepped, ev = nce_fields(row)
    out = {"key": key, "accession": accession, "nce": nce, "nce_stepped": stepped, "collision_energy_ev": ev,
           "instrument_confidence": row.get("instrument_confidence", ""), "rows": str(rows)}
    for f in CATEGORICAL_FIELDS:
        out[f] = row.get(f, "") or ""
    out["context_key"] = context_key(out)
    return out


def accession_consensus(runs: list[dict], threshold: float) -> dict:
    """Per-field row-weighted majority over an accession's runs; blank unless share >= threshold.

    Collision energy votes as an (energy, unit) pair, so '30 eV' and '30 NCE' never combine."""
    out = {}
    weights = [max(int(r.get("rows") or 0), 1) for r in runs]
    total = sum(weights)
    for f in CATEGORICAL_FIELDS + ["instrument_confidence", "ms2_analyzer_source"]:
        c = Counter()
        for r, w in zip(runs, weights):
            c[r.get(f, "") or ""] += w
        value, n = c.most_common(1)[0]
        out[f] = value if n / total >= threshold else ""
    energy = Counter()
    for r, w in zip(runs, weights):
        energy[(r.get("nce", "") or "", (r.get("nce_unit", "") or "") if r.get("nce") else "")] += w
    (nce, unit), n = energy.most_common(1)[0]
    out["nce"], out["nce_unit"] = (nce, unit) if n / total >= threshold and nce else ("", "")
    if not out["instrument_model"]:
        out["instrument_confidence"] = "low"
    return out


def resolution_row(ontology: Ontology, name: str) -> dict:
    r = ontology.resolve(name)
    m = r.model
    attrs = ontology.series_attrs(r.series) if r.series else {}
    return {
        "instrument_model": m.model if m else "", "series": r.series, "vendor": r.vendor,
        "ms2_analyzer": (m.ms2_analyzer if m else "") or attrs.get("ms2_analyzer", ""),
        "activation": (m.activation if m else "") or attrs.get("activation", ""),
        "mobility": (m.mobility if m else "") or attrs.get("mobility", ""),
        "instrument_confidence": "high" if m else ("low" if r.resolved else ""),
    }


def load_sources(corpus_yaml: Path) -> list[dict]:
    import yaml  # only needed for corpus export

    data = yaml.safe_load(corpus_yaml.read_text())
    corpus = data.get("corpus", data)
    return corpus.get("sources") or []


def read_overrides(path: Path | None) -> dict[str, dict]:
    """Curated per-source overrides: TSV with source_id plus any CATEGORICAL_FIELDS/nce/note columns."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = [l for l in fh if not l.startswith("#") and l.strip()]
    return {r["source_id"]: r for r in csv.DictReader(rows, delimiter="\t")}


def accession_number(accession: str) -> int:
    return int(re.sub(r"\D", "", accession) or 0)


def distinctive_raw_name(key: str) -> bool:
    """Raw-file names specific enough that the same name in two accessions is the same deposited
    file (reanalysis), e.g. '20120611_exq1_miba_sa_hct116_silac_1'; 'run1' or 'sample_01' is not."""
    tokens = [t for t in re.split(r"[_\-. ]+", key) if t]
    return (len(key) >= 16 and len(tokens) >= 3 and any(c.isdigit() for c in key)
            and sum(any(c.isalpha() for c in t) for t in tokens) >= 2)


CONFIDENCE_RANK = {"high": 3, "medium": 2, "low": 1, "": 0}
MIN_SHARED_RAW_FILES = 3


def settle_analyzer(row: dict) -> dict:
    """On ion-trap/Orbitrap hybrids without an explicit (SDRF) MS2 analyzer, use the analyzer the
    activation implies (HCD/EThcD read in the Orbitrap, otherwise the ion trap / model default),
    so only evidenced analyzers produce '|ms2=' context keys."""
    if row.get("ms2_analyzer_source") == "sdrf" or row.get("series") not in HYBRID_ORBITRAP_SERIES:
        return row
    level = row.get("instrument_model") or f"series:{row['series']}"
    return dict(row, ms2_analyzer=default_analyzer(default_ontology(), level, row.get("activation", "")))


def harmonize_activation(row: dict) -> dict:
    """Make activation physically consistent with the instrument after fields are combined."""
    act, analyzer = row.get("activation", ""), row.get("ms2_analyzer", "")
    if analyzer == "tof" and act in ("hcd", "cid", "resonance_cid"):
        act = "beam_cid"
    elif analyzer and analyzer != "tof" and act == "beam_cid":
        act = "hcd"
    if row.get("series") in ORBITRAP_ONLY_SERIES and act in ("cid", "resonance_cid"):
        act = "hcd"
    return dict(row, activation=act)


def merge_reanalysed_runs(rows: list[dict]) -> dict:
    """Combine survey rows for one raw file seen in several accessions.

    Instrument fields come from the row with the most confident instrument evidence, activation
    from the row with the most confident activation evidence (ontology defaults rank last), NCE
    from the first row that has one; ties go to the lowest (original) accession.
    """
    ordered = sorted(rows, key=lambda r: accession_number(r["accession"]))

    def best(rank):
        return max(ordered, key=lambda r: (rank(r), -accession_number(r["accession"])))
    inst = best(lambda r: (CONFIDENCE_RANK.get(r.get("instrument_confidence", ""), 0), bool(r["instrument_model"])))
    act = best(lambda r: (r.get("activation_source") not in ("", "ontology_default"),
                          CONFIDENCE_RANK.get(r.get("activation_confidence", ""), 0)))
    nce = next((r for r in ordered if r.get("nce")), ordered[0])
    merged = dict(inst)
    for f in ("activation", "activation_source", "activation_confidence"):
        merged[f] = act.get(f, "")
    for f in ("nce", "nce_unit", "nce_source"):
        merged[f] = nce.get(f, "")
    for f in ("acquisition", "faims"):
        merged[f] = next((r[f] for r in ordered if r.get(f)), "")
    merged["merged_from"] = f"instrument:{inst['accession']};activation:{act['accession']}"
    return settle_analyzer(harmonize_activation(merged))


def cmd_export(a) -> int:
    ontology = Ontology()
    survey = Path(a.survey)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(survey / "run_acquisition_metadata.tsv", encoding="utf-8") as fh:
        runs = [settle_analyzer(r) for r in csv.DictReader(fh, delimiter="\t")]
    by_acc = defaultdict(list)
    by_key = defaultdict(list)
    for r in runs:
        by_acc[r["accession"]].append(r)
        if r["raw_file"]:
            by_key[r["raw_file"]].append(r)
    # Run-level table. A distinctive raw-file name in several accessions that also share other
    # distinctive names is one deposited file reanalysed in several projects; reanalysis projects
    # often list only their own instruments, so fields are merged from the strongest evidence
    # (see merge_reanalysed_runs). Any other reused name gets accession-qualified keys
    # ('<pxd>/<run>') only.
    # A distinctive name alone can still coincide ('control_sample_01'); a reanalysis reuses many
    # files of the original, so a pair of accessions is corroborated only when it shares at least
    # MIN_SHARED_RAW_FILES distinctive raw-file names.
    shared = Counter()
    for key, rs in by_key.items():
        accs = sorted({r["accession"] for r in rs})
        if len(accs) > 1 and distinctive_raw_name(key):
            shared.update(itertools.combinations(accs, 2))

    def same_files(key, accessions):
        return distinctive_raw_name(key) and all(
            shared[pair] >= MIN_SHARED_RAW_FILES for pair in itertools.combinations(sorted(accessions), 2))
    context_rows, collisions = [], []
    for key, rs in sorted(by_key.items()):
        signatures = {tuple(r[f] for f in CATEGORICAL_FIELDS + ["nce"]) for r in rs}
        accessions = sorted({r["accession"] for r in rs}, key=accession_number)
        if len(accessions) > 1 and not same_files(key, accessions):
            for r in rs:
                context_rows.append(context_row(f"{r['accession'].lower()}/{key}", r["accession"], r,
                                                int(r["rows"] or 0)))
            if len(signatures) > 1:
                collisions.append((key, accessions, "accession_qualified"))
            continue
        merged = merge_reanalysed_runs(rs) if len(rs) > 1 else rs[0]
        if len(signatures) > 1:
            collisions.append((key, accessions, merged["merged_from"]))
        context_rows.append(context_row(key, ";".join(accessions), merged,
                                        sum(int(r["rows"] or 0) for r in rs)))
    # Accession-level fallbacks for rows whose raw file is not in the survey.
    accession_rows = []
    for acc, rs in sorted(by_acc.items()):
        consensus = accession_consensus(rs, a.consensus_threshold)
        accession_rows.append(context_row(acc.lower(), acc, consensus, sum(int(r["rows"] or 0) for r in rs)))
    acc_context = {r["accession"]: r for r in accession_rows}
    # Source-level rows for the corpus YAML (legacy libraries carry a source-level instrument label).
    source_rows, unresolved = [], []
    overrides = read_overrides(Path(a.source_overrides) if a.source_overrides else None)
    for src in load_sources(Path(a.corpus)) if a.corpus else []:
        sid = str(src.get("id") or src.get("name") or "").strip()  # Rust accepts `name:` as an alias
        if not sid:
            raise SystemExit(f"corpus source without id/name: {src.get('path', '')}")
        label = ((src.get("metadata") or {}).get("instrument") or "").strip()
        m = ACCESSION_RE.search(f"{sid} {src.get('path', '')}")
        acc = m.group(0).upper() if m else ""
        row = {f: "" for f in CONTEXT_COLUMNS}
        how = []
        if acc in acc_context:
            row.update({k: v for k, v in acc_context[acc].items() if v})
            how.append("accession_consensus")
        if label:
            resolved = resolution_row(ontology, label)
            if resolved["vendor"]:
                # A source label overrides instrument fields; keep per-accession activation/NCE/acquisition.
                for f in ("instrument_model", "series", "vendor", "ms2_analyzer", "mobility",
                          "instrument_confidence"):
                    row[f] = resolved[f]
                row["activation"] = row["activation"] or resolved["activation"]
                how.append("source_label")
        if sid in overrides:
            for f, v in overrides[sid].items():
                if f in row and v:
                    row[f] = v
            how.append("override")
        if row["activation"] in ("hcd", "cid") and row["ms2_analyzer"] == "tof":
            row["activation"] = "beam_cid"
        if not (sid in overrides and overrides[sid].get("ms2_analyzer")):
            row = settle_analyzer(dict(row, ms2_analyzer_source=""))
        row.update({"key": f"source:{sid}", "accession": acc, "rows": ""})
        row["context_key"] = context_key(row)
        row["how"] = "+".join(how)
        row["label"] = label
        if not row["vendor"]:
            unresolved.append((sid, label))
        source_rows.append(row)
    # Label rows: canonicalize free-text instrument labels seen anywhere (rows without run/source match).
    labels = set()
    for r in runs:
        m = re.search(r"derived_instrument=([^;(]+)\(", r.get("evidence", ""))
        if m:
            labels.add(m.group(1).strip())
    labels |= {row["label"] for row in source_rows if row["label"]}
    labels |= {m for m in ontology.models}
    label_rows = []
    for label in sorted(labels, key=str.lower):
        resolved = resolution_row(ontology, label)
        if not resolved["vendor"]:
            continue
        row = {f: "" for f in CONTEXT_COLUMNS}
        row.update(resolved, key=f"label:{label.strip().lower()}")
        if row["activation"] in ("hcd", "cid") and row["ms2_analyzer"] == "tof":
            row["activation"] = "beam_cid"
        row["context_key"] = context_key(row)
        label_rows.append(row)
    label_rows = list({r["key"]: r for r in label_rows}.values())
    vocab = build_vocab(ontology)
    context_vocab = build_context_vocab(ontology, vocab)
    known_keys = {r["key"] for r in context_vocab}
    # A source row without any instrument, activation or energy evidence would shadow the record's
    # own instrument label in the loader (source keys are tried first); keep it in the audit only.
    lookup_source_rows = [r for r in source_rows
                          if r["context_key"] != "unknown" or r["nce"] or r["collision_energy_ev"]]
    all_rows = context_rows + accession_rows + lookup_source_rows + label_rows
    unknown_values = Counter()
    for row in all_rows:
        for f in CATEGORICAL_FIELDS:
            if row.get(f) and row[f] not in vocab[f]:
                unknown_values[(f, row[f])] += 1
        if row["context_key"] not in known_keys:
            unknown_values[("context_key", row["context_key"])] += 1
    if unknown_values:
        raise SystemExit(f"values missing from vocabulary: {dict(unknown_values)}")

    def write(path, rows, extra=()):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, CONTEXT_COLUMNS + list(extra), delimiter="\t", lineterminator="\n",
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    write(out / "acquisition_context.tsv", all_rows)
    write(out / "source_context_audit.tsv", source_rows, ("how", "label"))
    (out / "acquisition_vocab.json").write_text(json.dumps(vocab, indent=1))
    vocab_cols = ["id", "key", "parent_id", "inference_id"] + [f"{c}_id" for c in CONTEXT_COMPONENTS] + ["level"] + CONTEXT_COMPONENTS
    with open(out / "instrument_context_vocab.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, vocab_cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(context_vocab)
    used = Counter()
    for row in context_rows:
        used[row["context_key"]] += int(row["rows"] or 0)
    with open(out / "key_collisions.tsv", "w", encoding="utf-8") as fh:
        fh.write("key\taccessions\tmerged_from\n")
        fh.writelines(f"{k}\t{';'.join(v)}\t{c}\n" for k, v, c in collisions)
    report = {
        "run_keys": len(context_rows), "accession_keys": len(accession_rows), "source_keys": len(source_rows),
        "label_keys": len(label_rows), "context_vocab_size": len(context_vocab),
        "context_keys_by_precursor_rows": dict(used.most_common()),
        "resolved_key_collisions": len(collisions), "unresolved_sources": unresolved,
        "key_rule": "lowercase basename of raw file / run_id, '#scan=...' and .raw/.d/.wiff/.mzML/.mgf removed",
        "lookup_order": ["run key", "source:<source id>", "accession (lowercase pxd id)",
                         "label:<lowercase instrument label>", "unknown"],
    }
    (out / "export_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("ACQUISITION_EXPORT=COMPLETE")
    return 0


def cmd_resolve(a) -> int:
    ontology = Ontology()
    for name in a.names:
        r = ontology.resolve(name)
        m = r.model
        print("\t".join([name, m.model if m else "", r.series, r.vendor, m.ms2_analyzer if m else "",
                         m.activation if m else "", r.how, ";".join(r.candidates)]))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve")
    r.add_argument("names", nargs="+")
    s = sub.add_parser("survey")
    s.add_argument("--pride-root", required=True)
    s.add_argument("--roles", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--accessions", default="")
    s.add_argument("--no-fragments", action="store_true")
    e = sub.add_parser("export", help="training-context sidecar from a survey (+ corpus YAML sources)")
    e.add_argument("--survey", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--corpus", default="")
    e.add_argument("--source-overrides", default="")
    e.add_argument("--consensus-threshold", type=float, default=0.9)
    a = p.parse_args(argv)
    return {"resolve": cmd_resolve, "survey": cmd_survey, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
