#!/usr/bin/env python3
"""Summarize and gate a completed bounded MS2-head pilot."""
import argparse, csv, json, math, re
from pathlib import Path
import yaml

ARMS = ("baseline", "ctx0")

def _finite(value):
    try: return math.isfinite(float(value))
    except (TypeError, ValueError): return False

def _find(obj, names):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in names: return value
            found = _find(value, names)
            if found is not None: return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find(value, names)
            if found is not None: return found
    return None

def _layer_pair(meta):
    context = _find(meta, {"ms2_context_layers"})
    fragment = _find(meta, {"ms2_fragment_layers"})
    if context is None or fragment is None: raise ValueError("missing MS2 layer metadata")
    return int(context), int(fragment)

def _validation(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows: raise ValueError("empty validation metrics")
    def col(names):
        for n in names:
            if n in rows[0]: return n
        raise ValueError("missing validation metric: " + "/".join(names))
    cosine = col(("ms2_cosine_similarity", "ms2_spectrum_cosine", "ms2_cosine", "spectrum_cosine", "ms2_observed_cosine"))
    samples = col(("ms2_spectrum_count", "ms2_samples", "ms2_records"))
    values = [float(r[cosine]) for r in rows]
    counts = [int(r[samples]) for r in rows]
    if not all(_finite(v) for v in values) or len(set(counts)) != 1 or counts[0] < 128:
        raise ValueError("invalid or mismatched validation samples/cosines")
    return {"records": counts[0], "rows": len(rows), "cosine": values[-1], "cosine_column": cosine}

def summarize(pilot_run_dir, output_json):
    root = Path(pilot_run_dir).resolve()
    out = Path(output_json).resolve()
    if out.exists(): raise FileExistsError(out)
    plan = json.loads((root / "pilot_plan.json").read_text())
    report = {"run_path": str(root), "arms": {}, "gate": {"threshold": 0.002}}
    vals = {}
    for arm in ARMS:
        d = root / arm
        log = (d / "train.log").read_text()
        if not re.search(r"PILOT_PASS\s+arm=" + re.escape(arm) + r"\b", log):
            raise ValueError("missing real training PASS for " + arm)
        cfg = json.loads((d / "foundation_train.json").read_text())
        meta_path = d / "model/epoch_001/metadata.yaml"
        model_path = d / "model/epoch_001/model.safetensors"
        if not meta_path.is_file() or not model_path.is_file() or model_path.stat().st_size == 0:
            raise ValueError("missing checkpoint for " + arm)
        meta = yaml.safe_load(meta_path.read_text()) or {}
        val = _validation(d / "model/validation_metrics.tsv")
        vals[arm] = val
        layers = _layer_pair(meta)
        if layers != ((1, 1) if arm == "baseline" else (0, 1)):
            raise ValueError("unexpected MS2 layer counts for " + arm)
        f = cfg.get("foundation", {})
        if not isinstance(f, dict):
            raise ValueError("missing foundation config for " + arm)
        inverse = f.get("model", {}).get("inverse") if isinstance(f.get("model"), dict) else None
        if not isinstance(inverse, dict):
            raise ValueError("missing inverse model config for " + arm)
        normalization = _find(meta, {"target_normalization", "normalization", "normalization_stats"})
        if not isinstance(normalization, dict):
            raise ValueError("missing target normalization for " + arm)
        inverse_objective = {k: v for k, v in f.items() if "inverse" in k and "evaluation" not in k}
        report["arms"][arm] = {"config_limits": {k: f.get(k) for k in ("batch_size", "property_batch_size", "epochs", "max_train_batches_per_epoch", "max_validation_batches")},
                               "train_data": f.get("train_data", cfg.get("train_data")),
                               "seeds": {k: f.get(k) for k in ("seed", "init_seed")},
                               "inverse_model": inverse,
                               "inverse_training_objective": inverse_objective,
                               "model_bytes": model_path.stat().st_size, "validation": val,
                               "ms2_layers": layers,
                               "target_normalization": normalization}
    if vals["baseline"]["records"] != vals["ctx0"]["records"] or vals["baseline"]["cosine_column"] != vals["ctx0"]["cosine_column"]:
        raise ValueError("mismatched validation samples")
    reports = report["arms"]
    if json.dumps(reports["baseline"]["target_normalization"], sort_keys=True) != json.dumps(reports["ctx0"]["target_normalization"], sort_keys=True):
        raise ValueError("target normalization mismatch")
    for key, label in (("train_data", "train_data"), ("seeds", "seeds"), ("inverse_model", "inverse model"), ("inverse_training_objective", "inverse training objective")):
        if json.dumps(reports["baseline"][key], sort_keys=True) != json.dumps(reports["ctx0"][key], sort_keys=True):
            raise ValueError(label + " mismatch")
    if json.dumps(reports["baseline"]["config_limits"], sort_keys=True) != json.dumps(reports["ctx0"]["config_limits"], sort_keys=True):
        raise ValueError("arm config limits mismatch")
    drop = vals["baseline"]["cosine"] - vals["ctx0"]["cosine"]
    report["ctx0_vs_baseline_cosine_drop"] = drop
    report["gate"]["pass"] = _finite(drop) and drop <= 0.002
    report["interpretation"] = {"validation": "historical TRAIN-only fine-tuning holdout, unseen in fine-tuning but not pretraining", "sample_identity_note": "Sample identities were not independently verified; this comparison checks deterministic config and count only.", "no_claims": ["CPU gain", "inverse accuracy"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    p = argparse.ArgumentParser(); p.add_argument("pilot_run_dir"); p.add_argument("output_json"); args = p.parse_args(); print(json.dumps(summarize(**vars(args)), indent=2))
if __name__ == "__main__": main()
