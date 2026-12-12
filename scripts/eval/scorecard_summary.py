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

Ablation labels from `F2_CONTEXT_ABLATION` (`LABEL@mode`) are kept as separate rows.

Usage: scorecard_summary.py scores.tsv [--meta meta.tsv] > summary.tsv
"""
from __future__ import annotations

import argparse
import csv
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


def summarize(scores, charges: dict[str, str]) -> list[dict]:
    groups = defaultdict(list)
    for row in scores:
        if row["prediction"] in ("", "NA"):
            continue
        target, prediction = float(row["target"]), float(row["prediction"])
        keys = [(row["label"], row["task"], "all")]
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
    args = parser.parse_args(argv)
    charges = {r["corpus_record_index"]: r["charge"] for r in read_rows(args.meta)} if args.meta else {}
    writer = csv.DictWriter(sys.stdout, COLUMNS, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    for row in summarize(read_rows(args.scores), charges):
        writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v))
                         for k, v in row.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
