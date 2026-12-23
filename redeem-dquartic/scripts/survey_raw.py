"""Survey raw data on Codon: per accession, file count, size, formats, and PRIDE metadata
(title, instruments, DIA hint). Input: raw_inventory.tsv (size, path) and bruker_dirs.txt."""
import collections
import json
import re
import sys
import urllib.request

inv, dirs = sys.argv[1], sys.argv[2]
tot = collections.defaultdict(lambda: [0, 0, set()])
for line in open(inv):
    s, p = line.rstrip("\n").split("\t", 1)
    m = re.search(r"(PXD\d{6}|MSV\d{9})", p)
    if m:
        t = tot[m.group(1)]
        t[0] += 1
        t[1] += int(s)
        t[2].add(p.lower().rsplit(".", 1)[-1])
for line in open(dirs):
    m = re.search(r"(PXD\d{6}|MSV\d{9})", line)
    if m:
        tot[m.group(1)][0] += 1
        tot[m.group(1)][2].add("d")
print("acc\tfiles\tGB\text\tdia_hint\tinstruments\ttitle")
for a, (n, b, e) in sorted(tot.items(), key=lambda kv: -kv[1][1]):
    title = inst = hint = ""
    if a.startswith("PXD"):
        try:
            url = f"https://www.ebi.ac.uk/pride/ws/archive/v3/projects/{a}"
            j = json.load(urllib.request.urlopen(url, timeout=20))
            title = j.get("title", "")
            inst = ",".join(i.get("name", "") for i in j.get("instruments", []))
            txt = " ".join([title, j.get("description", ""), j.get("sampleProcessingProtocol", ""),
                            j.get("dataProcessingProtocol", ""), " ".join(j.get("keywords", []))]).lower()
            if re.search(r"\bdia\b|data.independent|swath|dia-pasef|diapasef", txt):
                hint = "DIA"
        except Exception:
            title = "?"
    exts = ",".join(sorted(e))
    print(f"{a}\t{n}\t{b / 1e9:.0f}\t{exts}\t{hint}\t{inst}\t{title[:90]}")
