#!/usr/bin/env python3
"""Check dynamic-length Foundation ONNX invariance against max-length fixtures.

Usage: foundation_length_invariance.py model.onnx expected_dir [--lengths 8,16,32]
The fixture is cropped along the residue axis and MS2 is compared only on valid
cleavages. Mixed-length batches are checked against independent runs.
"""
import argparse
from pathlib import Path
import numpy as np
import onnxruntime as ort

U32 = {"residue_ids", "instrument_ids"}
SEQ_INPUTS = {"atom_features": (1,), "adjacency": (1,), "atom_mask": (1,),
              "residue_ids": (1,), "residue_mask": (1,)}

def load_case(case, inputs):
    out = {}
    rank_tail = {"atom_features": [24, 12], "adjacency": [24, 24], "atom_mask": [24],
                 "residue_ids": [], "residue_mask": []}
    for i in inputs:
        dt = np.uint32 if i.name in U32 else np.float32
        a = np.fromfile(case / i.name, dt)
        tail = rank_tail.get(i.name)
        if tail is not None:
            width = int(np.prod(tail)) if tail else 1
            out[i.name] = a.reshape([1, a.size // width] + tail)
        else:
            out[i.name] = a.reshape([1, -1]) if a.size > 1 else a.reshape(1)
    return out

def crop(feed, length):
    out = {}
    for name, value in feed.items():
        axes = SEQ_INPUTS.get(name)
        if axes is None:
            out[name] = value.copy()
        else:
            out[name] = value
            for axis in axes:
                out[name] = out[name].take(np.arange(length), axis=axis)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("expected")
    ap.add_argument("--lengths", default="8,16,32")
    args = ap.parse_args()
    so = ort.SessionOptions(); so.log_severity_level = 3
    session = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs(); outputs = [x.name for x in session.get_outputs()]
    cases = sorted(x for x in Path(args.expected).iterdir() if x.is_dir())
    if not cases: raise SystemExit("no fixture cases found")
    for case in cases:
        full = load_case(case, inputs)
        baseline = session.run(outputs, full)
        max_len = full["residue_mask"].shape[1]
        residues = int(full["residue_mask"].sum())
        for length in map(int, args.lengths.split(",")):
            # Crop padding only: a shorter crop drops real residues and changes the peptide.
            if length < max(2, residues) or length > max_len: continue
            short = crop(full, length)
            got = session.run(outputs, short)
            pairs = ((got[0], baseline[0]), (got[1], baseline[1]),
                     (got[2][:, :length-1], baseline[2][:, :length-1]))
            if not all(np.all(np.isfinite(g)) and np.all(np.isfinite(b)) for g, b in pairs):
                raise SystemExit(f"{case.name} length={length}: nonfinite prediction")
            drt = float(np.max(np.abs(got[0] - baseline[0])))
            dccs = float(np.max(np.abs(got[1] - baseline[1])))
            dms2 = float(np.max(np.abs(got[2][:, :length-1] - baseline[2][:, :length-1])))
            if max(drt, dccs, dms2) > 1e-4:
                raise SystemExit(f"{case.name} length={length}: rt={drt:.3e} ccs={dccs:.3e} ms2={dms2:.3e}")
            print(f"{case.name} length={length} rt={drt:.2e} ccs={dccs:.2e} ms2={dms2:.2e}")
        # Mixed-length batch must equal independent runs for every row.
        lengths = [min(max_len, 8), min(max_len, 16)]
        if all(x >= 2 for x in lengths):
            batch_len = max(lengths)
            rows = [crop(full, n) for n in lengths]
            mixed = {}
            for k, value in full.items():
                parts = []
                for row, n in zip(rows, lengths):
                    x = row[k]
                    if k == "adjacency":
                        pad = ((0, 0), (0, batch_len-n), (0, 0), (0, 0))
                    elif k in SEQ_INPUTS:
                        pad = ((0, 0), (0, batch_len-n)) + ((0, 0),) * (x.ndim-2)
                    else:
                        pad = None
                    parts.append(np.pad(x, pad) if pad else x)
                mixed[k] = np.concatenate(parts)
            got = session.run(outputs, mixed)
            for row, n in enumerate(lengths):
                ref = session.run(outputs, rows[row])
                assert np.max(np.abs(got[0][row] - ref[0][0])) < 1e-4
                assert np.max(np.abs(got[1][row] - ref[1][0])) < 1e-4
                assert np.max(np.abs(got[2][row, :n-1] - ref[2][0, :n-1])) < 1e-4
            print(f"{case.name} mixed={lengths} padded_to={batch_len} ok")

if __name__ == "__main__": main()
