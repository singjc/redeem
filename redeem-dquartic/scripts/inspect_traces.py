"""Per-column sizes of a dquartic run store, plus one assembled query window in numpy.

usage: inspect_traces.py STORE.parquet [QUERIES.tsv] [T]
"""
import csv
import sys

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

path = sys.argv[1]
f = pq.ParquetFile(path)
md = f.metadata
print(f"== {path}: {md.num_rows} scans, {md.num_row_groups} row groups")
meta = f.schema_arrow.metadata or {}
print({k.decode(): v.decode()[:60] for k, v in meta.items() if not k.startswith(b"ARROW")})
sizes = {}
for g in range(md.num_row_groups):
    for c in range(md.num_columns):
        col = md.row_group(g).column(c)
        name = col.path_in_schema.split(".")[0]
        sizes[name] = sizes.get(name, 0) + col.total_compressed_size
total = sum(sizes.values())
for k, v in sorted(sizes.items(), key=lambda kv: -kv[1]):
    print(f"  {k:8s} {v / 1e6:9.1f} MB {100 * v / total:5.1f}%")

if len(sys.argv) > 2:
    q = next(csv.DictReader(open(sys.argv[2]), delimiter="\t"))
    mz, rt, t = float(q["mz"]), float(q["rt"]), int(sys.argv[3]) if len(sys.argv) > 3 else 32
    tab = pq.read_table(path)
    ms2 = tab.filter(pc.and_(pc.equal(tab["level"], 2),
                             pc.and_(pc.less_equal(tab["lo"], mz), pc.greater_equal(tab["hi"], mz))))
    win = ms2.filter(pc.equal(ms2["window"], ms2["window"][0])).sort_by("rt")
    start = max(0, min(int(np.searchsorted(win["rt"].to_numpy(), rt)) - t // 2, win.num_rows - t))
    win = win.slice(start, t)
    mzs = [np.asarray(m) for m in win["mz"].to_pylist()]
    ints = [np.exp2(np.asarray(i, dtype=np.float64) / 1024) - 1 for i in win["int"].to_pylist()]
    tracks, inverse = np.unique(np.concatenate(mzs), return_inverse=True)
    dense = np.zeros((len(tracks), len(mzs)))
    dense[inverse, np.repeat(np.arange(len(mzs)), [len(m) for m in mzs])] = np.concatenate(ints)
    print(f"  query {q['precursor_id']} mz={mz:.4f} rt={rt:.1f}: MS2 window "
          f"[{win['lo'][0]}, {win['hi'][0]}] -> dense {dense.shape}, density {(dense > 0).mean():.2f}")
