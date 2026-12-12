#!/usr/bin/env python3
"""Log an embedding-space report (scripts/eval/embed_analyze.py output) to Trackio.

One Trackio run per checkpoint label, named `embed_<label>` in group `embedding-report`:
every `<label>_{tsne,umap,table}_*.png` of the report directory as an image under `embed/<name>`, and the
`<label>_dataset_clustering.tsv` / `<label>_swap_ms2.tsv` tables, all at `--step`.

  TRACKIO_DIR=/path/to/trackio python foundation_trackio_embed.py REPORT_DIR LABEL... \\
      --project redeem-foundation --step 15
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


# `<label>_<kind>_*.png` files written by scripts/eval/embed_analyze.py.
PNG_KINDS = ("tsne", "umap", "table")


def payload(report: Path, label: str) -> dict:
    import trackio
    from PIL import Image

    out = {}
    # Only the analyzer's own filename kinds, so labels `ckpt` and `ckpt_v2` stay separate.
    pngs = [p for kind in PNG_KINDS for p in report.glob(f"{label}_{kind}_*.png")]
    for png in sorted(pngs):
        key = png.stem[len(label) + 1:]
        out[f"embed/{key}"] = trackio.Image(Image.open(png).convert("RGB"), caption=f"{label} {key}")
    for name in ("dataset_clustering", "swap_ms2"):
        path = report / f"{label}_{name}.tsv"
        if path.exists():
            with path.open() as handle:
                rows = list(csv.reader(handle, delimiter="\t"))
            if len(rows) > 1:
                out[f"embed/{name}"] = trackio.Table(columns=rows[0], data=rows[1:])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path)
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--project", default="redeem-foundation")
    ap.add_argument("--group", default="embedding-report")
    ap.add_argument("--step", type=int, default=0)
    args = ap.parse_args(argv)
    import trackio

    for label in args.labels:
        data = payload(args.report, label)
        if not data:
            raise SystemExit(f"no {label}_*.png or tables in {args.report}")
        trackio.init(project=args.project, name=f"embed_{label}", group=args.group,
                     config={"report": str(args.report.resolve()), "label": label}, resume="allow")
        try:
            trackio.log(data, step=args.step)
        finally:
            trackio.finish()
        print(f"logged embed_{label}: {len(data)} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
