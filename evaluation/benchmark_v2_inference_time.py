#!/usr/bin/env python3
"""
benchmark_v2_inference_time.py
==============================
使用 neuron_sdk_wrapper_v2 (NeuronRuntimeV2 非同步 API) 對 DLA 模型進行
推論速度量測。

與 benchmark_DLA_inference_time.py 的差異：
  - 只保留 V2 非同步推論路徑，移除 V1 比較。
  - 不需要 multiprocessing 隔離，可直接於同一 Process 內執行。
  - 支援 argparse，可方便地指定模型路徑、迭代次數、執行緒數。

Usage（在容器內執行）:
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_v2_inference_time.py

    # 自訂參數
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_v2_inference_time.py \
        --model /app/LayerSensing/TrackNet/Tracknet1000/weights/best_core1_relax_opt3.dla \
        --iterations 200 \
        --nb-threads 4 \
        --backlog 2048 \
        --warmup 10
"""

import os
import sys
import time
import threading
import argparse
import statistics

import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.dirname(ROOT_DIR)
NEURON_MODULE_DIR = os.path.join(PROJECT_ROOT, "NeuronModule")

for _search in [
    "/app",
    "/NeuronModule",
    NEURON_MODULE_DIR,
    PROJECT_ROOT,
]:
    if _search not in sys.path:
        sys.path.insert(0, _search)

# ── Import neuron_sdk_wrapper_v2 ──────────────────────────────────────────────
try:
    from NeuronModule.neuron_sdk_wrapper_v2 import NeuronInference
except ImportError:
    try:
        from neuron_sdk_wrapper_v2 import NeuronInference
    except ImportError:
        print("[ERROR] Cannot import neuron_sdk_wrapper_v2. "
              "Please run inside the container or check NEURON_MODULE_DIR.")
        sys.exit(1)

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL = os.path.join(
    PROJECT_ROOT,
    "LayerSensing", "TrackNet", "Tracknet1000", "weights",
    "best_core1_relax_opt3.dla"
)
DEFAULT_ITERATIONS = 100
DEFAULT_NB_THREADS = 4
DEFAULT_BACKLOG    = 2048
DEFAULT_WARMUP     = 10

# Input size: 10 frames × 640×640 × float32 (與 LayerSensing pipeline 一致)
INPUT_SIZE_BYTES = 10 * 640 * 640 * 4


# ── Benchmark function ────────────────────────────────────────────────────────

def benchmark_v2(dla_path: str,
                 iterations: int = DEFAULT_ITERATIONS,
                 nb_threads: int = DEFAULT_NB_THREADS,
                 backlog: int    = DEFAULT_BACKLOG,
                 warmup: int     = DEFAULT_WARMUP) -> dict:
    """
    使用 neuron_sdk_wrapper_v2 非同步 API 量測推論速度。

    Parameters
    ----------
    dla_path   : DLA 模型檔案路徑
    iterations : 正式量測的推論次數
    nb_threads : NeuronRuntimeV2 的 worker thread 數量
    backlog    : NeuronRuntimeV2 的請求佇列深度
    warmup     : 暖機推論次數（結果不納入統計）

    Returns
    -------
    dict with benchmark statistics
    """
    print(f"\n{'='*60}")
    print(f"  DLA      : {os.path.basename(dla_path)}")
    print(f"  Threads  : {nb_threads}  |  Backlog: {backlog}")
    print(f"  Warmup   : {warmup}  |  Iterations: {iterations}")
    print(f"{'='*60}")

    # 1. 建立模型
    print("[Init] Loading Neuron Model (V2)...")
    try:
        model = NeuronInference(dla_path, nbThreads=nb_threads, backlog=backlog)
    except Exception as e:
        print(f"[ERROR] Failed to create NeuronInference: {e}")
        raise
    print("[Init] Model loaded.")

    # 2. 產生 dummy input
    dummy_input = np.zeros(INPUT_SIZE_BYTES, dtype=np.uint8)

    # 3. Warmup（不納入計時）
    print(f"[Warmup] Running {warmup} iterations...")
    for i in range(warmup):
        model.enqueue(dummy_input, i)
        model.get_results()
    print(f"[Warmup] Done.")

    # 4. 正式量測：非同步 enqueue + fetcher thread
    print(f"[Benchmark] Running {iterations} asynchronous iterations...")
    latencies_ms = []
    enqueue_times = {}
    lock = threading.Lock()

    def fetcher():
        received = 0
        while received < iterations:
            req_id, _ = model.get_results()
            if req_id == -1:
                continue
            t_done = time.time()
            with lock:
                t_start = enqueue_times.get(req_id)
            if t_start is not None:
                with lock:
                    latencies_ms.append((t_done - t_start) * 1000)
            received += 1

    fetch_thread = threading.Thread(target=fetcher, daemon=True, name="fetcher")

    start_time = time.time()
    fetch_thread.start()

    for i in range(iterations):
        with lock:
            enqueue_times[i] = time.time()
        model.enqueue(dummy_input, i)

    fetch_thread.join()
    end_time = time.time()

    # 5. 傳送 EOS 信號讓 C++ Queue 清空
    try:
        model.enqueue(dummy_input, -1)
    except Exception:
        pass

    # 6. 計算統計
    total_time     = end_time - start_time
    throughput_fps = iterations / total_time

    avg_ms   = statistics.mean(latencies_ms)   if latencies_ms else float('nan')
    p50_ms   = statistics.median(latencies_ms) if latencies_ms else float('nan')
    p95_ms   = (sorted(latencies_ms)[int(len(latencies_ms) * 0.95)]
                if len(latencies_ms) >= 20 else float('nan'))
    min_ms   = min(latencies_ms)               if latencies_ms else float('nan')
    max_ms   = max(latencies_ms)               if latencies_ms else float('nan')
    stdev_ms = (statistics.stdev(latencies_ms) if len(latencies_ms) >= 2
                else float('nan'))

    # 7. 列印結果
    print(f"\n{'='*60}")
    print(f"  RESULT — {os.path.basename(dla_path)}")
    print(f"{'='*60}")
    print(f"  Total time     : {total_time:.3f} s  ({iterations} iters)")
    print(f"  Throughput     : {throughput_fps:.2f} inferences/s")
    print(f"  Latency (ms):")
    print(f"    mean  = {avg_ms:.2f}")
    print(f"    p50   = {p50_ms:.2f}")
    print(f"    p95   = {p95_ms:.2f}")
    print(f"    min   = {min_ms:.2f}")
    print(f"    max   = {max_ms:.2f}")
    print(f"    stdev = {stdev_ms:.2f}")
    print(f"{'='*60}\n")

    del model

    return {
        'dla':            os.path.basename(dla_path),
        'total_time':     total_time,
        'throughput_fps': throughput_fps,
        'avg_ms':         avg_ms,
        'p50_ms':         p50_ms,
        'p95_ms':         p95_ms,
        'min_ms':         min_ms,
        'max_ms':         max_ms,
        'stdev_ms':       stdev_ms,
        'iterations':     iterations,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark neuron_sdk_wrapper_v2 DLA inference time (V2 async API only)"
    )
    parser.add_argument(
        '--model', '-m',
        action='append',
        dest='models',
        metavar='DLA_PATH',
        help=f'DLA model file path. Can be specified multiple times. '
             f'(default: best_core1_relax_opt3.dla)',
    )
    parser.add_argument(
        '--iterations', '-n',
        default=DEFAULT_ITERATIONS, type=int,
        help=f'Number of measurement iterations (default: {DEFAULT_ITERATIONS})'
    )
    parser.add_argument(
        '--nb-threads',
        default=DEFAULT_NB_THREADS, type=int,
        help=f'NeuronRuntimeV2 worker threads (default: {DEFAULT_NB_THREADS})'
    )
    parser.add_argument(
        '--backlog',
        default=DEFAULT_BACKLOG, type=int,
        help=f'NeuronRuntimeV2 request queue depth (default: {DEFAULT_BACKLOG})'
    )
    parser.add_argument(
        '--warmup', '-w',
        default=DEFAULT_WARMUP, type=int,
        help=f'Number of warmup iterations (default: {DEFAULT_WARMUP})'
    )
    return parser.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    # 若使用者未指定 --model，使用預設路徑
    model_paths = args.models if args.models else [DEFAULT_MODEL]

    all_results = []
    for model_path in model_paths:
        if not os.path.exists(model_path):
            print(f"[WARN] Model file not found: {model_path}")
            continue
        try:
            result = benchmark_v2(
                dla_path   = model_path,
                iterations = args.iterations,
                nb_threads = args.nb_threads,
                backlog    = args.backlog,
                warmup     = args.warmup,
            )
            all_results.append(result)
        except Exception as e:
            print(f"[ERROR] Benchmark failed for {model_path}: {e}")

    # ── Multi-model comparison summary ────────────────────────────────────────
    if len(all_results) > 1:
        print("\n" + "="*60)
        print("  MULTI-MODEL SUMMARY")
        print("="*60)
        print(f"  {'Model':<42} {'Avg(ms)':>8} {'FPS':>8}")
        print("-"*60)
        for r in all_results:
            print(f"  {r['dla']:<42} {r['avg_ms']:>8.2f} {r['throughput_fps']:>8.2f}")
        print("="*60)
