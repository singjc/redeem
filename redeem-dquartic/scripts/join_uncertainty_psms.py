#!/usr/bin/env python3
"""Join deconvolution uncertainty to Sage PSMs and prepare scoring features.

The output is a Sage-compatible TSV with spectrum_cv and agreement columns.  It is
intended as input to the develop redeem-scoring command (`redeem classifiers score`)
when that command is available on Codon.
"""
import argparse, csv

p = argparse.ArgumentParser()
p.add_argument("psms")
p.add_argument("uncertainty")
p.add_argument("output")
p.add_argument("--without-uncertainty", action="store_true")
a = p.parse_args()

u = {}
with open(a.uncertainty, newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        u[r["precursor_id"]] = r
with open(a.psms, newline="") as src, open(a.output, "w", newline="") as dst:
    rd = csv.DictReader(src, delimiter="\t")
    fields = list(rd.fieldnames or [])
    if not a.without_uncertainty:
        fields += [x for x in ("spectrum_cv", "agreement") if x not in fields]
    wr = csv.DictWriter(dst, fieldnames=fields, delimiter="\t", extrasaction="ignore")
    wr.writeheader()
    for row in rd:
        # Sage spectrum identifiers are normally the pseudo-spectrum title.
        key = row.get("spectrum", row.get("spectrum_id", row.get("filename", "")))
        m = u.get(key, {})
        if not a.without_uncertainty:
            row["spectrum_cv"] = m.get("spectrum_cv", "")
            row["agreement"] = m.get("agreement", "")
        wr.writerow(row)
