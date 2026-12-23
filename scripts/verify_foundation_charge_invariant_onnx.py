#!/usr/bin/env python3
"""ONNX Runtime check for `model.peptide.charge_invariant_rt` Foundation exports.

Produce the artifacts first (writes `<dir>/invariant` and `<dir>/legacy`):

    REDEEM_CHARGE_INVARIANT_ORT_DIR=<dir> cargo test -p redeem-foundation --lib \
        dump_charge_invariant_native_for_ort -- --ignored
    REDEEM_CHARGE_INVARIANT_ORT_DIR=<dir> cargo test -p redeem-foundation-onnx \
        --test model_export dump_charge_invariant_onnx_for_ort -- --ignored

then run `python scripts/verify_foundation_charge_invariant_onnx.py <dir>` with
`onnxruntime` and `numpy` installed. Each directory holds one exported graph and the same
peptide under several precursor contexts (charge/m/z/NCE/instrument), with the native
Candle outputs. The script checks that:

* ORT matches native Candle for rt/ccs/ms2 in both exports;
* in the charge-invariant export, ORT `rt` is bit-identical across every context while
  `ccs` still changes;
* in the legacy export, `rt` does change with context (the check is not vacuous).
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUTS = [
    "atom_features",
    "adjacency",
    "atom_mask",
    "residue_ids",
    "residue_mask",
    "charge",
    "charge_present",
    "precursor_mz",
    "precursor_mz_present",
    "nce",
    "nce_present",
    "instrument_ids",
    "instrument_present",
]


def load_cases(directory: Path):
    cases = defaultdict(dict)
    for line in (directory / "index.tsv").read_text().splitlines():
        case, name, dtype, dims, file = line.split("\t")
        shape = tuple(int(d) for d in dims.split(",") if d)
        array = np.fromfile(directory / file, dtype=np.dtype(dtype).newbyteorder("<"))
        cases[int(case)][name] = array.reshape(shape)
    return [cases[k] for k in sorted(cases)]


def run(directory: Path):
    session = ort.InferenceSession(
        str(directory / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    results = []
    for case in load_cases(directory):
        rt, ccs, ms2 = session.run(["rt", "ccs", "ms2"], {n: case[n] for n in INPUTS})
        for name, value in (("rt", rt), ("ccs", ccs), ("ms2", ms2)):
            native = case[f"native_{name}"]
            np.testing.assert_allclose(
                value.reshape(native.shape), native, rtol=1e-4, atol=1e-5,
                err_msg=f"{directory.name}: ORT {name} differs from native Candle",
            )
        results.append((case, rt, ccs, ms2))
    return results


def describe(case):
    return (
        f"charge={case['charge'].tolist()} present={case['charge_present'].tolist()} "
        f"mz={case['precursor_mz'].tolist()} nce={case['nce'].tolist()} "
        f"instrument={case['instrument_ids'].tolist()}"
    )


def main() -> int:
    root = Path(sys.argv[1])
    print(f"onnxruntime {ort.__version__}")

    invariant = run(root / "invariant")
    reference_rt = invariant[0][1]
    for case, rt, ccs, _ in invariant:
        print(f"invariant {describe(case)} rt={rt.ravel().tolist()} ccs={ccs.ravel().tolist()}")
        if rt.tobytes() != reference_rt.tobytes():
            raise SystemExit("FAIL: charge-invariant ORT rt changed with precursor context")
    if len({ccs.tobytes() for _, _, ccs, _ in invariant}) < 2:
        raise SystemExit("FAIL: ORT ccs ignored precursor context")
    if len({ms2.tobytes() for _, _, _, ms2 in invariant}) < 2:
        raise SystemExit("FAIL: ORT ms2 ignored precursor context")

    legacy = run(root / "legacy")
    for case, rt, ccs, _ in legacy:
        print(f"legacy    {describe(case)} rt={rt.ravel().tolist()} ccs={ccs.ravel().tolist()}")
    if len({rt.tobytes() for _, rt, _, _ in legacy}) < 2:
        raise SystemExit("FAIL: legacy rt is unexpectedly context-free; check is vacuous")

    print(
        "PASS: ORT matches native; charge-invariant rt is bit-identical across "
        f"{len(invariant)} contexts while ccs/ms2 change; legacy rt varies"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
