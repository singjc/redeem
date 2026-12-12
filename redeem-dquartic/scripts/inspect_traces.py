"""Size per column and one decoded row for dquartic trace Parquet files."""
import sys

import numpy as np
import pyarrow.parquet as pq

for path in sys.argv[1:]:
    f = pq.ParquetFile(path)
    md = f.metadata
    print(f"== {path}: {md.num_rows} rows, {md.num_row_groups} row groups")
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
        print(f"  {k:14s} {v / 1e6:9.1f} MB {100 * v / total:5.1f}%")
    r = f.read_row_group(0).slice(0, 1).to_pylist()[0]
    t = len(r["ms1_rt"])
    decode = lambda q: np.exp2(np.array(q, dtype=np.float64).reshape(-1, t) / 1024) - 1
    ms1, ms2 = decode(r["ms1_int"]), decode(r["ms2_int"])
    print(f"  row 0 {r['precursor_id']} mz={r['mz']:.4f} rt={r['rt']:.1f}: T={t}, "
          f"windows={len(r['ms2_win_lo'])}, MS1 {ms1.shape}, MS2 {ms2.shape}, "
          f"MS2 density={(ms2 > 0).mean():.2f}, max={ms2.max():.3g}")
