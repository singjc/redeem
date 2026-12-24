"""Which single-query peptides does the joint model lose, and what do their spectra look like?

Usage (Codon, in a small srun: the parquet lists need more memory than a login node allows):
  lost_peptides.py runs/search_<single-query> runs/search_<joint>
Compares peptides at 1% spectrum q, then the joint model's pseudo-spectrum peak counts for the
same precursor ids as the single-query PSMs of the peptides it loses."""
import csv, re, sys, collections, statistics as st
import pyarrow.parquet as pq
def peps(path):
    best = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        if r["label"] == "1" and float(r["spectrum_q"]) <= 0.01:
            p = re.sub(r"[^A-Z]", "", re.sub(r"\[.*?\]", "", r["peptide"]))
            best.setdefault(p, r["scannr"])
    return best
sq_dir, j_dir = sys.argv[1], sys.argv[2]
sq = peps(f"{sq_dir}/sage_model/results.sage.tsv"); jt = peps(f"{j_dir}/sage_model/results.sage.tsv")
print(f"single-query {len(sq)}  joint {len(jt)}  both {len(sq.keys() & jt.keys())}  sq-only {len(sq.keys()-jt.keys())}  joint-only {len(jt.keys()-sq.keys())}")
def peaks(d):
    import pyarrow.compute as pc
    t = pq.read_table(f"{d}/model.parquet", columns=["precursor_id", "ms2_mz"])
    ids = t.column("precursor_id").to_pylist()
    lens = pc.fill_null(pc.list_value_length(t.column("ms2_mz")), 0).to_pylist()
    return dict(zip(ids, lens))
ns, nj = None, None
for name, d, ids in [("single-query", sq_dir, sq), ("joint", j_dir, jt)]:
    n = peaks(d)
    if name == "joint": nj = n
    else: ns = n
    allv = list(n.values())
    print(f"{name}: {len(allv)} pseudo-spectra, empty {sum(v==0 for v in allv)/len(allv):.2%}, median peaks {st.median(allv)}")
lost = sq.keys() - jt.keys()
# For each lost peptide, look up the joint pseudo-spectrum of the same precursor id (scannr of the sq PSM).
hits = [nj.get(sq[p]) for p in lost]
present = [h for h in hits if h is not None]
print(f"lost peptides: {len(lost)}; same precursor id exported by joint: {len(present)}; of those empty: {sum(h==0 for h in present)}, median peaks joint {st.median(present) if present else 'na'} vs single-query {st.median([ns[sq[p]] for p in lost if sq[p] in ns])}")
b = collections.Counter(min(h, 20)//5*5 for h in present)
print("joint peak-count bins for lost peptides (0,5,10,15,20+):", dict(sorted(b.items())))
