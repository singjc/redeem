#!/usr/bin/env python3
"""Prepare a bounded, source-limited two-arm MS2-head pilot."""
import argparse
import csv
import json
import itertools
import re
import tempfile
from pathlib import Path

import yaml

from prepare_ms2_head_smoke import VARIANTS, bounded_table, prepare as prepare_smoke

PILOT_ARMS = {"baseline": VARIANTS["baseline"], "ctx0": VARIANTS["ctx0"]}
MAX_ROWS = 65536
MAX_CYCLES = 64
MAX_VALIDATION_BATCHES = 32
MAX_MANIFEST_ENTRIES = 50000
SEED = 20261218
_SEQUENCE_RE = re.compile(r"\(UniMod:\d+\)")


def _historical_train_sequences(manifest):
    partitions = {}
    with Path(manifest).open(newline="") as handle:
        reader = csv.DictReader((line for line in handle if not line.lstrip().startswith("#")), delimiter="\t")
        if not reader.fieldnames or not {"sequence", "partition"}.issubset(reader.fieldnames):
            raise ValueError("historical manifest requires sequence and partition columns")
        count = 0
        for row in itertools.islice(reader, MAX_MANIFEST_ENTRIES):
            count += 1
            sequence = _SEQUENCE_RE.sub("", row["sequence"]).replace(".", "")
            if not re.fullmatch(r"[A-Z]+", sequence):
                continue
            partition = row["partition"].strip().lower()
            if partition not in {"train", "validation", "test"}:
                raise ValueError("unknown historical partition " + partition)
            if sequence in partitions and partitions[sequence] != partition:
                raise ValueError("conflicting historical manifest partition for " + sequence)
            partitions[sequence] = partition
    return partitions, count


def _filter_source(source, destination, partitions):
    with Path(source).open(newline="") as inp, Path(destination).open("w", newline="") as out:
        reader = csv.DictReader(inp, delimiter="\t")
        if not reader.fieldnames or "sequence" not in reader.fieldnames:
            raise ValueError("expected OpenSWATH transition sequence column")
        writer = csv.DictWriter(out, reader.fieldnames, delimiter="\t")
        writer.writeheader()
        total_keys = set()
        unknown_keys = set()
        nontrain_keys = set()
        kept_keys = set()
        kept = 0
        for row in reader:
            key = (row["sequence"], row["precursor_charge"], row["precursor_mz"])
            total_keys.add(key)
            sequence = _SEQUENCE_RE.sub("", row["sequence"]).replace(".", "")
            partition = partitions.get(sequence)
            if partition == "train":
                writer.writerow(row)
                kept += 1
                kept_keys.add(key)
            elif partition in {"validation", "test"}:
                nontrain_keys.add(key)
            else:
                unknown_keys.add(key)
    return {"source_precursors_before_filter": len(total_keys),
            "source_transitions_after_filter": kept,
            "historical_train_precursors": len(kept_keys),
            "excluded_unknown_precursors": len(unknown_keys),
            "excluded_historical_nontrain_precursors": len(nontrain_keys)}


def prepare(prepared_run, training_config, output_dir, student_checkpoint, teacher_checkpoint,
            source_id="openswath_finetuning", max_rows=MAX_ROWS, cycles=MAX_CYCLES,
            validation_batches=MAX_VALIDATION_BATCHES, historical_manifest=None):
    if cycles < 1 or cycles > MAX_CYCLES:
        raise ValueError("cycles must be between 1 and 64")
    if max_rows < 64 or max_rows > MAX_ROWS:
        raise ValueError("max_rows must be between 64 and 65536")
    if validation_batches < 1 or validation_batches > MAX_VALIDATION_BATCHES:
        raise ValueError("validation_batches must be between 1 and 32")
    if not historical_manifest:
        raise ValueError("historical_manifest is required")
    partitions, manifest_entries = _historical_train_sequences(historical_manifest)
    original_foundation = json.loads(Path(training_config).read_text())["foundation"]
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        run = yaml.safe_load(Path(prepared_run).read_text())
        sources = [s for s in run["corpus"]["sources"] if s["id"] == source_id]
        if len(sources) != 1:
            raise ValueError("require exactly one source with id " + source_id)
        identity = (source_id + " " + str(sources[0]["path"])).lower()
        if any(accession.lower() in identity for accession in original_foundation.get("holdout_accessions", [])):
            raise ValueError("refusing to pilot-train a protected holdout source")
        bounded = Path(temporary) / "bounded.tsv"
        bounded_stats = bounded_table(sources[0]["path"], bounded, max_rows)
        filtered = Path(temporary) / "historical_train.tsv"
        filtering = _filter_source(bounded, filtered, partitions)
        if filtering["historical_train_precursors"] < 256:
            raise ValueError("historical TRAIN subset has fewer than 256 precursor keys")
        if filtering["excluded_unknown_precursors"] > filtering["source_precursors_before_filter"] * 0.05:
            raise ValueError("unknown precursor fraction exceeds 5%: "
                             + json.dumps(filtering, sort_keys=True)
                             + "; no pilot output written or training scheduled")
        run["corpus"]["sources"] = [dict(sources[0], path=str(filtered))]
        filtered_run = Path(temporary) / "prepared.yaml"
        filtered_run.write_text(yaml.safe_dump(run, sort_keys=False))
        stats = prepare_smoke(filtered_run, training_config, output, student_checkpoint, teacher_checkpoint,
                              source_id=source_id, max_rows=max_rows, train_batches=cycles, variants=PILOT_ARMS)

    for name in PILOT_ARMS:
        config_path = output / name / "foundation_train.json"
        config = json.loads(config_path.read_text())
        foundation = config["foundation"]
        foundation.update(batch_size=8, property_batch_size=16, epochs=1,
                          max_train_batches_per_epoch=cycles, max_validation_batches=validation_batches,
                          validation_metric_min_ccs_records=0, telemetry=None, blind_validation=False,
                          inverse_evaluation_records=0, generation_evaluation_records=0,
                          seed=SEED, init_seed=SEED)
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    plan = {"arms": list(PILOT_ARMS), "source_counts": {"transition_rows": stats["transition_rows"], "precursors": stats["precursors"]},
            "claim": "source-bounded, not representative of the full corpus", "gate": f"MS2 observed cosine drop <= 0.002 versus baseline on up to {validation_batches * 8} fixed validation records",
            "wall_clock": "strict 180 seconds per arm", "full_training": "not automatic", "max_rows": max_rows,
            "cycles": cycles, "stage_updates": cycles * 5, "validation_batches": validation_batches,
            "historical_manifest": str(Path(historical_manifest).resolve()), "historical_manifest_entries_read": manifest_entries,
            "historical_train_sequences": sum(p == "train" for p in partitions.values()),
            "bounded_source_counts": bounded_stats, "historical_filtering": filtering,
            "validation_claim": "new split from historical TRAIN only; unseen in fine-tuning, not pretraining"}
    (output / "pilot_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return {**stats, "arms": list(PILOT_ARMS), "pilot_plan": str(output / "pilot_plan.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-run", required=True)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--historical-manifest", required=True)
    parser.add_argument("--source-id", default="openswath_finetuning")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS)
    parser.add_argument("--cycles", type=int, default=MAX_CYCLES)
    parser.add_argument("--validation-batches", type=int, default=MAX_VALIDATION_BATCHES)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
