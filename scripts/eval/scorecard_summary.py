#!/usr/bin/env python3
"""Headline summary of an F2 scorecard (`foundation_f2_scorecard score` output).

Reads `scores.tsv` (one row per checkpoint label, task and record) and, optionally, a TSV
with `corpus_record_index` and `charge` columns for the same corpus (`--meta`), and prints one
TSV row per (label, task, charge group):

  rt   MAE (harmonized minutes)
  ms2  mean cosine
  ccs  MAE, signed bias and median/mean relative error in percent

CCS absolute error grows with ion size, so a raw MAE hides how good a CCS model is and is not
comparable across charges or with published predictors. The relative error is. With `--meta`
CCS is also broken down by charge (2, 3, 4+). Suitable `--meta` files: the scorecard `meta`
table (`foundation_f2_scorecard meta`, or `F2_META_OUT` with `score` where that option is
available), or `*_rows.tsv` from `foundation_embed`, but only when its `corpus_record_index`
values refer to the same corpus as the scorecard run.

With `--by-instrument` (needs `--meta` with `context_key` or `instrument`) every task is also
summarised per instrument class (`inst:timsTOF`, `inst:Orbitrap`, `inst:SCIEX TOF`, ...), and with
`--holdout PXD1+PXD2` per dataset split (`split:held-out` / `split:seen`, from the PRIDE accession
in the meta `source`).

Ablation labels from `F2_CONTEXT_ABLATION` (`LABEL@mode`) are kept as separate rows.

Usage: scorecard_summary.py scores.tsv [--meta meta.tsv] [--by-instrument] [--holdout PXD..]
       > summary.tsv
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read_rows(path: Path):
    with open(path, encoding="utf-8") as fh:
        yield from csv.DictReader((line for line in fh if not line.startswith("#")), delimiter="\t")


def charge_group(charge: str) -> str:
    try:
        z = int(charge)
    except ValueError:
        return "z?"
    return "z4+" if z >= 4 else f"z{z}"


def instrument_class(name: str) -> str:
    """Instrument class of a structured context key or a free-text instrument name."""
    n = (name or "").lower()
    if n in ("", "na", "nan", "unknown") or n.startswith("unknown|"):
        return "unknown"
    if "timstof" in n:
        return "timsTOF"
    if "astral" in n:
        return "Orbitrap Astral"
    if any(k in n for k in ("sciex", "tripletof", "zenotof")):
        return "SCIEX TOF"
    if any(k in n for k in ("orbitrap", "exactive", "exploris", "lumos", "fusion", "eclipse",
                            "ascend", "tribrid")):
        return "Orbitrap"
    if "ltq" in n or "ion_trap" in n:
        return "ion trap"
    return "other"


def accession(source: str) -> str | None:
    m = re.search(r"pxd(\d{6})(?!\d)", source or "", re.I)
    return f"PXD{m.group(1)}" if m else None


def record_groups(meta_rows, by_instrument: bool, holdout: set[str]) -> dict[str, list[str]]:
    """Extra summary groups per corpus record: instrument class and/or held-out split."""
    out: dict[str, list[str]] = {}
    for r in meta_rows:
        groups = []
        if by_instrument:
            # Prefer the structured context key; fall back to the raw instrument when the key
            # names no recognised instrument (an acquisition lookup miss gives "unknown", a
            # vendor-level key such as "vendor:bruker" gives "other").
            cls = instrument_class(r.get("context_key", ""))
            if cls in ("unknown", "other"):
                raw = instrument_class(r.get("instrument", ""))
                if raw not in ("unknown", "other") or cls == "unknown":
                    cls = raw
            groups.append(f"inst:{cls}")
        if holdout:
            held = accession(r.get("source", "")) in holdout
            groups.append("split:held-out" if held else "split:seen")
        out[r["corpus_record_index"]] = groups
    return out


def summarize(scores, charges: dict[str, str], extra: dict[str, list[str]] | None = None) -> list[dict]:
    groups = defaultdict(list)
    extra = extra or {}
    for row in scores:
        if row["prediction"] in ("", "NA"):
            continue
        target, prediction = float(row["target"]), float(row["prediction"])
        keys = [(row["label"], row["task"], "all")]
        keys += [(row["label"], row["task"], g) for g in extra.get(row["corpus_record_index"], [])]
        if row["task"] == "ccs" and charges:
            keys.append((row["label"], "ccs", charge_group(charges.get(row["corpus_record_index"], ""))))
        for key in keys:
            groups[key].append((target, prediction))
    out = []
    for (label, task, group), pairs in sorted(groups.items()):
        row = {"label": label, "task": task, "group": group, "n": len(pairs)}
        if task == "ms2":
            row["mean_cosine"] = statistics.fmean(p for _, p in pairs)
        else:
            errors = [p - t for t, p in pairs]
            row["mae"] = statistics.fmean(abs(e) for e in errors)
            row["bias"] = statistics.fmean(errors)
            if task == "ccs":
                relative = [100.0 * abs(p - t) / t for t, p in pairs if t > 0]
                row["median_rel_pct"] = statistics.median(relative) if relative else None
                row["mean_rel_pct"] = statistics.fmean(relative) if relative else None
        out.append(row)
    return out


COLUMNS = ["label", "task", "group", "n", "mean_cosine", "mae", "bias", "median_rel_pct", "mean_rel_pct"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--meta", type=Path, help="TSV with corpus_record_index and charge columns for the scored corpus (adds CCS by charge)")
    parser.add_argument("--by-instrument", action="store_true",
                        help="also summarise per instrument class (needs --meta)")
    parser.add_argument("--holdout", default="",
                        help="PRIDE accessions held out of training, joined with + or , (needs --meta)")
    args = parser.parse_args(argv)
    holdout = {a.strip().upper() for a in re.split(r"[+,]", args.holdout) if a.strip()}
    if (args.by_instrument or holdout) and not args.meta:
        parser.error("--by-instrument and --holdout need --meta")
    meta = list(read_rows(args.meta)) if args.meta else []
    charges = {r["corpus_record_index"]: r["charge"] for r in meta}
    extra = record_groups(meta, args.by_instrument, holdout)
    writer = csv.DictWriter(sys.stdout, COLUMNS, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    for row in summarize(read_rows(args.scores), charges, extra):
        writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v))
                         for k, v in row.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
