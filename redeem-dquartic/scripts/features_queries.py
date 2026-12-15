"""biosaur2 MS1 features -> dquartic queries (no peptide hypothesis): monoisotopic m/z, charge 2-4,
at least 2 isotopes, RT apex in seconds. precursor_id is F<row>/<charge>.
Usage: features_queries.py features.tsv queries.tsv"""
import csv
import sys

n = 0
with open(sys.argv[2], "w") as out:
    out.write("precursor_id\tmz\tcharge\trt\n")
    for i, r in enumerate(csv.DictReader(open(sys.argv[1]), delimiter="\t")):
        z = int(r["charge"])
        if 2 <= z <= 4 and int(r["nIsotopes"]) >= 2:
            out.write(f"F{i}/{z}\t{float(r['mz']):.4f}\t{z}\t{float(r['rtApex']) * 60:.3f}\n")
            n += 1
print("feature queries:", n)
