"""Tests for foundation_trackio_sync.py on a synthetic training output directory.

Run: python -m pytest scripts/telemetry/test_foundation_trackio_sync.py
(needs trackio, numpy, matplotlib; plotly optional).
"""

import argparse
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

if importlib.util.find_spec("trackio") is None:
    pytest.skip("trackio is not installed", allow_module_level=True)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sync", HERE / "foundation_trackio_sync.py")
sync = importlib.util.module_from_spec(spec)
sys.modules["sync"] = sync
spec.loader.exec_module(sync)


def write_run(run_dir: Path, epochs: int, telemetry: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    history = ["epoch\ttrain_total\tvalidation_total"]
    metrics = ["epoch\trt_mae_native\tretrieval_mrr\tms2_cosine_similarity"]
    for epoch in range(1, epochs + 1):
        history.append(f"{epoch}\t{1.0 / epoch:.6f}\t{1.2 / epoch:.6f}")
        metrics.append(f"{epoch}\t{5.0 / epoch:.6f}\t\t0.8")
    (run_dir / "training_history.tsv").write_text("\n".join(history) + "\n")
    (run_dir / "validation_metrics.tsv").write_text("\n".join(metrics) + "\n")
    (run_dir / "training.yaml").write_text("batch_size: 8\nmodel:\n  peptide:\n    model_dim: 32\n")
    if telemetry:
        for epoch in range(1, epochs + 1):
            write_telemetry(run_dir, epoch)


def write_telemetry(run_dir: Path, epoch: int) -> None:
    rng = np.random.default_rng(epoch)
    sequences = ["PEPTIDEK", "ACDEFGHIK", "LLGGVKR", "MNPQSTVWYR", "SAMPLER"]
    forward, inverse = [], []
    for index, sequence in enumerate(sequences):
        length = len(sequence)
        mods = [{"residue_index": 0, "site": "residue", "mass_delta": 15.9949, "unimod_id": 35}] \
            if sequence.startswith("M") else []
        forward.append({
            "record_index": index, "peptidoform": sequence, "sequence": sequence,
            "modifications": mods, "length": length, "charge": 2, "nce": 27.0,
            "instrument": None, "rt_target": 10.0 * index, "rt_pred": 10.0 * index + 1,
            "ccs_target": 400.0 + index, "ccs_pred": None, "ms2_cosine": 0.9, "ms2_points": 3,
            "ms2_observed": [[1, 0, 1.0], [2, 2, 0.5], [3, 3, 0.2]] if index < 3 else None,
            "ms2_predicted": rng.random((length - 1, 8)).tolist() if index < 3 else None,
        })
        ions = sync.fragment_ions(sequence, mods)
        peaks = sorted([[ion[0], float(rng.random())] for ion in ions[:6]] + [[999.0, 0.3]])
        inverse.append({
            "record_index": index, "peptidoform": sequence, "sequence": sequence,
            "modifications": mods, "length": length, "charge": 2, "precursor_mz": 500.0,
            "nll": 2.0 / epoch, "retrieval_rank": index + 1,
            "retrieval_top_k": [{"case": 0, "peptidoform": sequences[0], "score": 0.9}],
            "generated": "PEPTLDEK" if index < 2 else None,
            "generated_sequence": "PEPTLDEK" if index < 2 else None,
            "generated_modifications": [] if index < 2 else None,
            "generated_exact": (index == 0) if index < 2 else None,
            "generated_il_equivalent": (index == 0) if index < 2 else None,
            "peak_count": len(peaks), "peaks": peaks,
        })
    data = {
        "schema": "redeem.foundation.telemetry/v1", "epoch": epoch, "global_update": 10 * epoch,
        "learning_rate": 1e-4, "rt_objective": "Normalized", "ms2_channels": sync.DEFAULT_CHANNELS,
        "weights": [
            {"name": "peptide.encoder.w", "shape": [64, 128], "numel": 8192, "mean": 0.0,
             "std": 0.1, "min": -0.3, "max": 0.3 + 0.01 * epoch, "abs_mean": 0.08,
             "l2": 9.0 + epoch, "histogram_counts": [1] * 64},
            {"name": "inverse.decoder.b", "shape": [8], "numel": 8, "mean": None, "std": None,
             "min": None, "max": None, "abs_mean": None, "l2": None, "histogram_counts": [0] * 64},
        ],
        "forward": forward,
        "forward_embeddings": {"matrices": [["encoder", rng.random((5, 6)).tolist()],
                                            ["contrastive", rng.random((5, 4)).tolist()]]},
        "inverse": inverse,
        "inverse_embeddings": {"matrices": [["peptide", rng.random((5, 4)).tolist()],
                                            ["spectrum", rng.random((5, 4)).tolist()]]},
    }
    telemetry = run_dir / "telemetry"
    telemetry.mkdir(exist_ok=True)
    (telemetry / f"epoch_{epoch:03d}.json").write_text(json.dumps(data))


def metric_names(trackio_dir: Path, project: str) -> dict:
    database = sqlite3.connect(trackio_dir / f"{project}.db")
    names: dict[str, set] = {}
    for run, step, metrics in database.execute("SELECT run_name, step, metrics FROM metrics"):
        names.setdefault(run, set()).update(json.loads(metrics))
    return names


def test_fragment_ions_match_known_b_and_y_masses():
    ions = {label: mz for mz, label, _ in sync.fragment_ions("PEPTIDEK", [])}
    assert ions["b2+"] == pytest.approx(227.1026, abs=1e-3)
    assert ions["y1+"] == pytest.approx(147.1128, abs=1e-3)
    assert ions["y2+"] == pytest.approx(276.1554, abs=1e-3)
    assert ions["y2++"] == pytest.approx(138.5813, abs=1e-3)


def run_sync(args, storage_mode):
    """Each sync in a fresh interpreter: trackio fixes TRACKIO_DIR at import."""
    env = dict(os.environ, TRACKIO_STORAGE_MODE=storage_mode)
    result = subprocess.run([sys.executable, str(HERE / "foundation_trackio_sync.py"), *args],
                            capture_output=True, text=True, timeout=300, env=env)
    assert result.returncode == 0, result.stderr[-3000:]
    return 0


# "jsonl" is what Trackio picks on NFS/GPFS: fragments that the sync script must import.
@pytest.mark.parametrize("storage_mode", ["sqlite", "jsonl"])
def test_backfill_then_incremental_sync(tmp_path, storage_mode):
    trackio_dir = tmp_path / "trackio"
    run = tmp_path / "run_demo_1" / "model"
    plain = tmp_path / "plain"
    write_run(run, epochs=2, telemetry=True)
    write_run(plain, epochs=3, telemetry=False)
    # An old run from before validation_metrics.tsv: its history alone is logged.
    (plain / "validation_metrics.tsv").unlink()
    args = ["--project", "demo", "--trackio-dir", str(trackio_dir), "--projector-dir",
            str(tmp_path / "projector"), str(run), f"legacy={plain}"]
    assert run_sync(args, storage_mode) == 0
    names = metric_names(trackio_dir, "demo")
    assert set(names) == {"run_demo_1", "legacy"}
    for key in ("loss/train_total", "metrics/rt_mae_native", "weights/global_l2",
                "weights_hist/peptide.encoder.w", "val/rt_pred_vs_target", "val/ms2_examples",
                "embeddings/encoder_by_rt_target", "embeddings/spectrum_vs_peptide",
                "inverse/sample_mrr", "inverse/cases", "inverse/generation_spectra",
                "weights_l2_change/peptide.encoder"):
        assert key in names["run_demo_1"], key
    assert "metrics/retrieval_mrr" not in names["run_demo_1"]  # blank cells are skipped
    assert "weights/global_l2" not in names["legacy"]
    assert "loss/train_total" in names["legacy"]
    assert not any(key.startswith("metrics/") for key in names["legacy"])
    epoch_dir = tmp_path / "projector/run_demo_1/epoch_002"
    assert (epoch_dir / "projector_config.pbtxt").exists()
    if importlib.util.find_spec("tensorboard") is not None:
        assert list(epoch_dir.glob("events.out.tfevents.*"))  # a run TensorBoard can list
    state_files = list((trackio_dir / "redeem_sync_state").glob("*.json"))
    assert len(state_files) == 2 and not list((trackio_dir / "redeem_sync_state").glob("*.partial"))

    # A rerun logs nothing new; a new epoch logs exactly that epoch.
    database = sqlite3.connect(trackio_dir / "demo.db")
    before = database.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    assert run_sync(args, storage_mode) == 0
    assert database.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == before
    write_run(run, epochs=3, telemetry=True)
    assert run_sync(args, storage_mode) == 0
    steps = {row[0] for row in database.execute(
        "SELECT step FROM metrics WHERE run_name='run_demo_1'")}
    assert steps == {1, 2, 3}
    assert database.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == before + 2


def test_read_tsv_ignores_a_row_without_its_newline(tmp_path):
    path = tmp_path / "history.tsv"
    # Every tab of epoch 2 is written, but its last value and newline are not.
    path.write_text("epoch\ttrain_total\tvalidation_total\n1\t0.5\t0.6\n2\t0.4\t")
    assert set(sync.read_tsv(path)) == {1}
    path.write_text("epoch\ttrain_total\tvalidation_total\n1\t0.5\t0.6\n2\t0.4\t0.45\n")
    assert sync.read_tsv(path)[2]["validation_total"] == pytest.approx(0.45)
    path.write_text("epoch\ttrain")  # header still being written
    assert sync.read_tsv(path) == {}


def test_one_dimensional_embeddings_still_plot():
    cases = [{"peptidoform": f"P{i}", "length": 5 + i, "rt_target": float(i)} for i in range(4)]
    coords, ratio = sync.pca(np.arange(4.0).reshape(4, 1))
    assert coords.shape == (4, 2) and np.all(coords[:, 1] == 0) and ratio.shape == (2,)
    matrix = np.arange(4.0).reshape(4, 1).tolist()
    assert sync.embedding_scatter(matrix, cases, "length", "t") is not None
    assert sync.paired_embedding_scatter(matrix, matrix, cases) is not None


def test_state_paths_do_not_collide(tmp_path):
    assert sync.state_path(tmp_path, "a__b", "c") != sync.state_path(tmp_path, "a", "b__c")


def test_legacy_state_is_adopted_once(tmp_path):
    legacy = tmp_path / "demo__run1.json"
    legacy.write_text(json.dumps({"run_dir": "/r", "scalars": [1, 2], "telemetry": [1]}))
    state_file, state = sync.load_state(tmp_path, "demo", "run1")
    assert state["scalars"] == [1, 2] and state["project"] == "demo"
    assert state_file.exists() and not legacy.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_failed_generation_counts_against_rates():
    cases = [
        {"peptidoform": "PEPTIDEK", "length": 8, "generated_exact": True,
         "generated_il_equivalent": True, "generated": "PEPTIDEK", "generation_attempted": True},
        {"peptidoform": "PEPTLDEK", "length": 8, "generated_exact": False,
         "generated_il_equivalent": False, "generated": None, "generation_attempted": True,
         "generation_error": "no EOS within 64 tokens"},
        {"peptidoform": "SAMPLER", "length": 7, "generated_exact": None,
         "generated_il_equivalent": None, "generation_attempted": False},
    ]
    args = argparse.Namespace(inverse_images=0, tolerance_da=0.02)
    payload = sync.inverse_payload({"inverse": cases}, args)
    assert payload["inverse/generation_exact"] == pytest.approx(0.5)
    assert payload["inverse/generation_il_equivalent"] == pytest.approx(0.5)
    assert payload["inverse/generation_failed"] == pytest.approx(0.5)
    assert sync.generated_label(cases[1]) == "failed: no EOS within 64 tokens"
    assert sync.fmt_cosine(0.0) == 0.0


def test_only_data_loss_warnings_block_the_checkpoint():
    import warnings

    def caught(message):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            warnings.warn(message)
        return records[0]

    assert sync.is_trackio_loss_warning(caught(
        "trackio failed to flush metric logs for run 'x': disk full. User code will continue, "
        "but this batch could not be persisted."))
    assert sync.is_trackio_loss_warning(caught(
        "Could not flush all logs within 30s. Some data may be buffered locally."))
    assert not sync.is_trackio_loss_warning(caught("trackio.log() skipped metric 'x': bad"))


def test_blind_metrics_are_logged_under_their_own_prefix():
    payload = sync.scalar_payload({"epoch": 1.0}, {"epoch": 1.0, "ms2_cosine_similarity": 0.84},
                                  {"epoch": 1.0, "ms2_cosine_similarity": 0.71, "rt_mae_native": None})
    assert payload["metrics/ms2_cosine_similarity"] == 0.84
    assert payload["blind/ms2_cosine_similarity"] == 0.71
    assert "blind/rt_mae_native" not in payload and "blind/epoch" not in payload
    assert not any(k.startswith("blind/") for k in sync.scalar_payload(None, {"x": 1.0}))


def test_stale_blind_file_is_ignored_when_config_turns_blind_validation_off(tmp_path):
    run = tmp_path / "run"
    write_run(run, epochs=1, telemetry=False)
    (run / "validation_metrics_blind.tsv").write_text("epoch\tms2_cosine_similarity\n")
    assert not sync.blind_validation_enabled(run)  # training.yaml without blind_validation
    (run / "training.yaml").write_text("blind_validation: true\nbatch_size: 8\n")
    assert sync.blind_validation_enabled(run)
    (run / "training.yaml").unlink()
    assert sync.blind_validation_enabled(run)  # no readable config: the file decides
