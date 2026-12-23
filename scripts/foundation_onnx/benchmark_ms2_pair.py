#!/usr/bin/env python3
"""Interleaved fused-output fixture timings and parity, not a cohort benchmark."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

from ms2_ablation import load_case, metrics


def benchmark(baseline, candidate, case, threads=1, reps=21):
    if threads < 1 or reps < 3:
        raise ValueError("require positive threads and at least three repetitions")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    sessions = {name: ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                for name, path in [("baseline", baseline), ("candidate", candidate)]}
    outputs = ["rt", "ccs", "ms2"]
    feeds, values = {}, {}
    for name, session in sessions.items():
        if not set(outputs).issubset({output.name for output in session.get_outputs()}):
            raise ValueError("both models must predict RT, CCS and MS2 together")
        feeds[name] = load_case(Path(case), session.get_inputs())
        for _ in range(3):
            values[name] = session.run(outputs, feeds[name])
    timings = {name: [] for name in sessions}
    ratios = []
    for repetition in range(reps):
        order = list(sessions) if repetition % 2 == 0 else list(reversed(sessions))
        pair = {}
        for name in order:
            started = time.perf_counter()
            sessions[name].run(outputs, feeds[name])
            pair[name] = (time.perf_counter() - started) * 1000
            timings[name].append(pair[name])
        ratios.append(pair["candidate"] / pair["baseline"])
    return {"kind": "single fixture, paired interleaved warm CPU inference",
            "case": str(case), "threads": threads, "repetitions": reps,
            "onnxruntime": ort.__version__, "optimization": "ORT_ENABLE_ALL",
            "baseline": str(baseline), "candidate": str(candidate),
            "median_ms": {name: float(np.median(times)) for name, times in timings.items()},
            "paired_candidate_over_baseline_median": float(np.median(ratios)),
            "timings_ms": timings,
            "parity": {name: metrics(values["baseline"][i], values["candidate"][i])
                       for i, name in enumerate(outputs)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("case", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--reps", type=int, default=21)
    parser.add_argument("--output", type=Path, required=True)
    arguments = vars(parser.parse_args())
    output = arguments.pop("output")
    report = benchmark(**arguments)
    text = json.dumps(report, indent=2) + "\n"
    with output.open("x") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
