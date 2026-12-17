import sys, json, time, collections, numpy as np, onnxruntime as ort
sys.path.insert(0, "/home/singjc/.jcode/scratch/redeem-distill/scripts/foundation_onnx")
from foundation_stress_parity import load_case
from pathlib import Path
model, exp, B = sys.argv[1], sys.argv[2], int(sys.argv[3])
so = ort.SessionOptions(); so.log_severity_level = 3
so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s0 = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
cases = []
for d in sorted(x for x in Path(exp).iterdir() if x.is_dir()):
    full = load_case(d, s0.get_inputs()); n = int(full["residue_mask"].sum())
    cases.append((abs(n-int(sys.argv[4])), n, full))
_, n, full = min(cases, key=lambda c: c[0])
feed = {}
for k, v in full.items():
    v = v[:, :n] if v.ndim >= 2 and v.shape[1] == 64 else v
    feed[k] = np.repeat(v, B, axis=0)
so.enable_profiling = True
s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
s.run(None, feed)
t = time.perf_counter(); R = 5
for _ in range(R): s.run(None, feed)
dt = (time.perf_counter() - t) / R
print(f"len={n} batch={B} {dt*1e3:.1f} ms/batch {B/dt:.0f} pep/s")
prof = json.load(open(s.end_profiling()))
by_op = collections.Counter(); by_mod = collections.Counter()
for e in prof:
    if e.get("cat") != "Node" or not e["name"].endswith("_kernel_time"): continue
    by_op[e["args"]["op_name"]] += e["dur"]
    nm = e["name"].replace("_kernel_time", "").strip("/")
    parts = [p for p in nm.split("/") if p]
    by_mod["/".join(parts[:2]) if len(parts) > 1 else nm[:40]] += e["dur"]
tot = sum(by_op.values())
print("op types:"); [print(f"  {v/tot*100:5.1f}% {k}") for k, v in by_op.most_common(10)]
print("modules:"); [print(f"  {v/tot*100:5.1f}% {k}") for k, v in by_mod.most_common(14)]
