"""Benchmark CPU (etap 5): PyTorch CPU vs ORT FP32 vs ORT INT8.

Te same wejscia dla trzech wariantow; warm-up >= 10, >= 100 pomiarow,
mediana i p95 w ms, batch 1 i batch 8, jawnie ustawiona liczba watkow.
"""
import json
import time

import numpy as np
import onnxruntime as ort
import psutil
import torch
from torch.utils.data import DataLoader

from src.config import (BATCH_SIZE, BENCH_RUNS_B1, BENCH_RUNS_B8, BENCH_THREADS,
                         BENCH_WARMUP, DATA_DIR, MODELS_DIR, RESULTS_DIR)
from src.dataset import ELPVDataset
from src.model import create_model, configure_strategy

proc = psutil.Process()


def time_variant(fn, n_runs):
    for _ in range(BENCH_WARMUP):
        fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return dict(median_ms=round(float(np.median(times)), 3),
                p95_ms=round(float(np.percentile(times, 95)), 3),
                mean_ms=round(float(np.mean(times)), 3), n=len(times))


def benchmark(strategy: str):
    torch.set_num_threads(BENCH_THREADS)

    ds = ELPVDataset(DATA_DIR / "test.csv", train=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    batches = [images.numpy() for images, _ in loader]
    batch1 = np.stack([b[0:1] for b in batches])  # (N,1,3,224,224)

    # --- PyTorch CPU ---
    model = create_model(pretrained=(strategy != "scratch"))
    model, _ = configure_strategy(model, strategy)
    model.load_state_dict(torch.load(f"checkpoints/resnet18_{strategy}.pth",
                                     map_location="cpu", weights_only=True))
    model.eval()

    def run_torch_b1(i):
        with torch.inference_mode():
            model(torch.from_numpy(batch1[i]))

    def run_torch_b8(i):
        with torch.inference_mode():
            model(torch.from_numpy(batches[i]))

    ram_before = proc.memory_info().rss
    res = dict(
        strategy=strategy, threads=BENCH_THREADS,
        batch1=time_variant(lambda: run_torch_b1(np.random.randint(len(batch1))), BENCH_RUNS_B1),
        batch8=time_variant(lambda: run_torch_b8(np.random.randint(len(batches))), BENCH_RUNS_B8),
        ram_mb=round((proc.memory_info().rss - ram_before) / 1e6, 1),
    )

    # --- ONNX Runtime FP32 i INT8 ---
    for variant, path in [("ort_fp32", MODELS_DIR / f"resnet18_{strategy}_fp32.onnx"),
                          ("ort_int8", MODELS_DIR / f"resnet18_{strategy}_int8.onnx")]:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = BENCH_THREADS
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), sess_options=opts,
                                    providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name

        def run_ort_b1(i, sess=sess, name=name):
            sess.run(None, {name: batch1[i]})

        def run_ort_b8(i, sess=sess, name=name):
            sess.run(None, {name: batches[i]})

        ram_before = proc.memory_info().rss
        res[variant] = dict(
            batch1=time_variant(lambda: run_ort_b1(np.random.randint(len(batch1))), BENCH_RUNS_B1),
            batch8=time_variant(lambda: run_ort_b8(np.random.randint(len(batches))), BENCH_RUNS_B8),
            ram_mb=round((proc.memory_info().rss - ram_before) / 1e6, 1),
            file_mb=round(path.stat().st_size / 1e6, 2),
        )

    with open(RESULTS_DIR / f"benchmark_{strategy}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    import sys
    benchmark(sys.argv[1] if len(sys.argv) > 1 else "layer4")
