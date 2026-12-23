"""Window layout of dquartic stores: per store, MS2 window count, median width (Th), m/z range
and cycle time. Usage: store_windows.py STORE.parquet... (prints TSV)."""
import statistics
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq

print("store\twindows\tmedian_width\tmin_width\tmax_width\tlo\thi\tcycle_s")
for path in sys.argv[1:]:
    try:
        t = pq.read_table(path, columns=["level", "window", "lo", "hi", "rt"])
    except Exception as e:
        print(f"{path}\terror {e}")
        continue
    ms2 = t.filter(pc.equal(t["level"], 2))
    ms1 = t.filter(pc.equal(t["level"], 1))
    win = {}
    for w, lo, hi in zip(ms2["window"].to_pylist(), ms2["lo"].to_pylist(), ms2["hi"].to_pylist()):
        win.setdefault(w, (lo, hi))
    widths = [hi - lo for lo, hi in win.values()] or [0.0]
    rt = sorted(ms1["rt"].to_pylist())
    cycle = statistics.median(b - a for a, b in zip(rt, rt[1:])) if len(rt) > 1 else 0.0
    lo = min((v[0] for v in win.values()), default=0.0)
    hi = max((v[1] for v in win.values()), default=0.0)
    name = path.rsplit("/", 1)[-1].removesuffix(".parquet")
    print(f"{name}\t{len(win)}\t{statistics.median(widths):.2f}\t{min(widths):.2f}\t{max(widths):.2f}"
          f"\t{lo:.0f}\t{hi:.0f}\t{cycle:.2f}")
