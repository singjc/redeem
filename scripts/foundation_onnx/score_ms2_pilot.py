#!/usr/bin/env python3
"""Score a fixed precursor cohort without silently intersecting model outputs.

MS2 uses observed channel 0..3 fragments and the established scorecard cosine
formula. RT is raw harmonized-frame MAE, not cross-calibrated RT MAE.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from compare_models import rows


def load_predictions(path):
    predictions = {}
    for row in rows(path):
        key = row["corpus_record_index"]
        if key in predictions:
            raise ValueError("duplicate precursor row " + key)
        values = np.array([float(value) for value in row["ms2"].split(",")])
        if values.size == 0 or values.size % 4 or not np.isfinite(values).all():
            raise ValueError("invalid four-channel MS2 prediction for " + key)
        rt, ccs = float(row["rt"]), float(row["ccs"])
        if not (math.isfinite(rt) and math.isfinite(ccs)):
            raise ValueError("nonfinite regression prediction for " + key)
        predictions[key] = (rt, ccs, values.reshape(-1, 4))
    if not predictions:
        raise ValueError("empty prediction cohort")
    return predictions


def score(targets, original, baseline, candidate):
    models = {name: load_predictions(path) for name, path in
              [("original", original), ("baseline", baseline), ("candidate", candidate)]}
    keys = models["original"].keys()
    if any(model.keys() != keys for model in models.values()):
        raise ValueError("model precursor identity sets differ, refusing intersection")
    scores = {name: {"rt": [], "ccs": [], "ms2": []} for name in models}
    outside = 0
    for target in rows(targets):
        key, task = target["corpus_record_index"], target["task"]
        if key not in keys:
            outside += 1
            continue
        if task not in ("rt", "ccs", "ms2"):
            raise ValueError("unsupported task " + task)
        if task == "ms2":
            fragments = [(int(a), int(b), float(c)) for a, b, c in
                         (fragment.split(":") for fragment in target["fragments"].split(";") if fragment)]
            if not fragments:
                continue
            for name, predictions in models.items():
                spectrum = predictions[key][2]
                if any(k < 0 or k >= len(spectrum) or ch < 0 or ch >= 4 or not math.isfinite(intensity)
                       for k, ch, intensity in fragments):
                    raise ValueError("unscorable observed fragment for " + key)
                predicted = np.array([spectrum[k, ch] for k, ch, _ in fragments])
                observed = np.array([intensity for _, _, intensity in fragments])
                denominator = math.sqrt(float(predicted @ predicted) + 1e-8) * math.sqrt(float(observed @ observed) + 1e-8)
                scores[name][task].append(max(-1.0, min(1.0, float(predicted @ observed) / denominator)))
        else:
            value = float(target["target"])
            if not math.isfinite(value):
                raise ValueError("nonfinite target for " + key)
            for name, predictions in models.items():
                scores[name][task].append(abs(predictions[key][0 if task == "rt" else 1] - value))
    result = {"precursors": len(keys), "target_rows_outside_fixed_cohort": outside, "models": {}}
    for name, tasks in scores.items():
        result["models"][name] = {task: {"n": len(values), "mean": float(np.mean(values)) if values else None}
                                  for task, values in tasks.items()}
    reference, current = result["models"]["original"], result["models"]["candidate"]
    limits = {"ms2": 0.002, "rt": 0.05, "ccs": 0.2}
    gates = {}
    for task, tolerance in limits.items():
        if current[task]["mean"] is None:
            gates[task] = False
        else:
            regression = (reference[task]["mean"] - current[task]["mean"] if task == "ms2"
                          else current[task]["mean"] - reference[task]["mean"])
            gates[task] = regression <= tolerance
    result["accuracy_limits"] = {"ms2_mean_cosine_drop": 0.002, "rt_raw_mae_increase": 0.05, "ccs_mae_increase": 0.2}
    result["accuracy_gates_vs_original"] = gates
    result["accuracy_pass"] = all(gates.values())
    result["promotion_note"] = "Accuracy only. Repeatable CPU speedup and independent inverse evaluation are also required."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets", "original", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = vars(parser.parse_args())
    output = arguments.pop("output")
    text = json.dumps(score(**arguments), indent=2) + "\n"
    with output.open("x") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
