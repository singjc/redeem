"""Tests for foundation_trackio_sync.py on a synthetic training output directory.

Run: python -m pytest scripts/telemetry/test_foundation_trackio_sync.py
(needs trackio, numpy, matplotlib; plotly optional).
"""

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
    assert (tmp_path / "projector/run_demo_1/epoch_002/projector_config.pbtxt").exists()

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
