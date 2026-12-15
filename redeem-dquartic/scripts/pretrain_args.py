"""Store, queries and instrument lists for a corpus pretrain, as shell assignments.
Every runs/corpus/<group>__<run>.parquet store with queries (<name>.queries.tsv, else
<name>.od.queries.tsv) is used, except held-out groups. The instrument key is the group's in the
manifest (name, group, role, instrument, path; no header), or OVERRIDE.
Usage: eval "$(python3 pretrain_args.py runs/corpus/manifest.tsv [held_out_regex])"
ProteoBench Astral stores keep their pair queries (runs/pairs_52748104)."""
import csv
import glob
import os
import re
import sys

OVERRIDE = {"pb_d5_mkh": "Orbitrap Astral|hcd", "pb_d6_timstof_lowinput": "series:timstof|beam_cid"}
PB_QUERIES = "runs/pairs_52748104/astral.train_queries.tsv"
held = re.compile(sys.argv[2] if len(sys.argv) > 2 else "pxd046285|pb_d4|pxd038947|pxd043658")
group_inst = {r[1]: r[3] for r in csv.reader(open(sys.argv[1]), delimiter="\t")}
stores, queries, inst = [], [], []
for store in sorted(glob.glob("runs/corpus/*__*.parquet")):
    name = os.path.basename(store)[: -len(".parquet")]
    group = name.split("__")[0]
    if held.search(group) or group not in group_inst:
        continue
    q = next((f"runs/corpus/{name}{s}" for s in (".queries.tsv", ".od.queries.tsv") if os.path.exists(f"runs/corpus/{name}{s}")), None)
    if group == "proteobench_astral":
        q = PB_QUERIES
    if q is None or os.path.getsize(q) < 1000:
        continue
    stores.append(store)
    queries.append(q)
    inst.append(OVERRIDE.get(group, group_inst[group]))
print(f"STORE={','.join(stores)}")
print(f"QUERIES={','.join(queries)}")
print(f"INSTRUMENT='{','.join(inst)}'")
print(f"# {len(stores)} stores: " + ", ".join(sorted(set(inst))), file=sys.stderr)
