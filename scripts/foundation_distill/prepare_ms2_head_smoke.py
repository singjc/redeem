#!/usr/bin/env python3
"""Prepare bounded MS2-head ablations, never reading the full training corpus.

This is a pipeline smoke, not a fidelity or generalization evaluation. Requires
PyYAML. Output paths must be new so a rerun cannot overwrite prior experiments.
"""
import argparse
import copy
import csv
import itertools
import json
from pathlib import Path

import yaml


VARIANTS = {"baseline": (1, 1), "ctx0": (0, 1), "frag0": (1, 0), "both0": (0, 0)}


def bounded_table(source, destination, max_rows):
    """Read at most max_rows + 1 transitions, discarding an incomplete last group."""
    if max_rows < 64:
        raise ValueError("smoke requires at least 64 transition rows")
    with Path(source).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"sequence", "precursor_charge", "precursor_mz"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("expected OpenSWATH transition columns: " + str(sorted(required)))
        rows = list(itertools.islice(reader, max_rows + 1))
        fields = reader.fieldnames
    key = lambda r: (r["sequence"], r["precursor_charge"], r["precursor_mz"])
    if len(rows) > max_rows:
        boundary = key(rows.pop())
        while rows and key(rows[-1]) == boundary:
            rows.pop()
    if len({key(row) for row in rows}) < 16:
        raise ValueError("bounded prefix contains fewer than 16 precursor groups")
    with Path(destination).open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return {"transition_rows": len(rows), "precursors": len({key(r) for r in rows})}


def prepare(prepared_run, training_config, output_dir, student_checkpoint, teacher_checkpoint,
            source_id="openswath_finetuning", max_rows=4096, train_batches=2, variants=None):
    if train_batches < 1 or train_batches > 64:
        raise ValueError("train_batches must be between 1 and 64 for a smoke")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    run = yaml.safe_load(Path(prepared_run).read_text())
    sources = [s for s in run["corpus"]["sources"] if s["id"] == source_id]
    if len(sources) != 1:
        raise ValueError("require exactly one source with id " + source_id)
    source = copy.deepcopy(sources[0])
    stats = bounded_table(source["path"], output / "transitions.tsv", max_rows)
    source["path"] = str(output / "transitions.tsv")
    run["corpus"]["sources"] = [source]
    run["corpus"].setdefault("loader", {})["fragment_channels"] = 8
    run.pop("benchmark_manifest", None)
    # Shared deterministic partition for all arms, derived from loaded records.
    run["benchmark_build"] = {
        "split": {"validation_fraction": 0.2, "test_fraction": 0.2},
        "modified_only": False,
    }
    prepared = output / "prepared_run.yaml"
    prepared.write_text(yaml.safe_dump(run, sort_keys=False))
    original = json.loads(Path(training_config).read_text())
    variants = VARIANTS if variants is None else variants
    for name, (ctx, frag) in variants.items():
        cfg = copy.deepcopy(original)
        cfg["output_file"] = str(output / name / "model")
        cfg["train_data"] = str(prepared)
        cfg["checkpoint_file"] = None
        f = cfg["foundation"]
        # The production validator deliberately rejects holdout accessions that
        # have no matching source. This smoke selects one non-holdout source.
        # Never use this relaxation for full training or promoted checkpoints.
        identity = (source["id"] + " " + str(sources[0]["path"])).lower()
        if any(accession.lower() in identity for accession in f.get("holdout_accessions", [])):
            raise ValueError("refusing to smoke-train a protected holdout source")
        f["holdout_accessions"] = []
        # The bounded source has MS2 labels, not measured mobility targets.
        # Keep the curriculum and inverse stage, but do not request a fitted
        # mobility-consensus stage from an empty eligible label set.
        f["mobility_consensus_supervision"] = False
        f.pop("resume_from_epoch", None)
        teacher_model = copy.deepcopy(f["model"])
        p = f["model"]["peptide"]
        p.update(transformer_layers=2, graph_layers=2, pair_dim=32, pair_ff_dim=64)
        p["graph_hidden_dim"] //= 2
        p["transformer_ff_dim"] //= 2
        f["model"]["specialists"].update(
            ms2_context_layers=ctx, ms2_fragment_layers=frag, mobility_layers=1)
        f["model"]["inverse"].update(spectrum_layers=2, decoder_layers=2)
        f.update(teacher_checkpoint=str(teacher_checkpoint),
                 teacher_initialization_checkpoint=str(student_checkpoint),
                 normalization_checkpoint=str(student_checkpoint),
                 teacher_model=teacher_model, epochs=1, seed=20261218,
                 save_epoch_checkpoints=True, max_train_batches_per_epoch=train_batches,
                 max_validation_batches=1, inverse_evaluation_records=0,
                 generation_evaluation_records=0, warmup_steps=1, telemetry={})
        f["distillation"] = dict(rt_weight=0.25, ccs_weight=0.25, ms2_weight=0.25,
                                 inverse_token_weight=0.0)
        # Preserve the existing inverse architecture and training objectives.
        # Only expensive inverse validation/generation probes are disabled here.
        arm = output / name
        arm.mkdir()
        (arm / "foundation_train.json").write_text(json.dumps(cfg, indent=2) + "\n")
    stats.update(variants=variants, max_train_batches=train_batches,
                 output_dir=str(output),
                 train_limit_unit="curriculum cycles (five stage updates each) for research_curriculum, batches otherwise",
                 purpose="pipeline smoke only, not an accuracy benchmark")
    (output / "preparation.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-run", required=True)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--source-id", default="openswath_finetuning")
    parser.add_argument("--max-rows", type=int, default=4096)
    parser.add_argument("--train-batches", type=int, default=2)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
