#!/usr/bin/env python3
"""
benchmark_v2_poolsize_compare.py
=================================
比較四種 Buffer Pool Size 策略對 NeuronRuntimeV2 推論速度的影響：

  Variant      | pool_size          | Module
  -------------|--------------------|---------------------------------
  2set         | 2 (固定最小值)      | neuron_sdk_wrapper_v2_2set
  nset         | nbThreads          | neuron_sdk_wrapper_v2_nset
  nplus1set    | nbThreads + 1      | neuron_sdk_wrapper_v2_nplus1set
  n2set (原版) | nbThreads * 2      | neuron_sdk_wrapper_v2

每個 variant 依序在獨立的 subprocess 中執行，避免 C++ extension 之間的衝突。
最後輸出統一的對比表格，可選擇性輸出 CSV。

Usage（在容器內執行）:
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_v2_poolsize_compare.py

    # 自訂參數
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_v2_poolsize_compare.py --model /app/LayerSensing/TrackNet/Tracknet1000/weights/best_core1_relax_opt3.dla --iterations 200 --nb-threads 4 --warmup 10 --csv /app/evaluation/results/poolsize_compare.csv
"""

import os
import sys
import json
import time
import argparse
import statistics
import csv
from multiprocessing import Process, Queue

import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT_DIR          = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT      = os.path.dirname(ROOT_DIR)
NEURON_MODULE_DIR = os.path.join(PROJECT_ROOT, "NeuronModule")

for _search in ["/app", "/NeuronModule", NEURON_MODULE_DIR, PROJECT_ROOT]:
    if _search not in sys.path:
        sys.path.insert(0, _search)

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

# Input size: 10 frames x 640x640 x float32 (與 LayerSensing pipeline 一致)
INPUT_SIZE_BYTES = 10 * 640 * 640 * 4

# ── Pool size variants ────────────────────────────────────────────────────────
#   (label, module_name, description)
VARIANTS = [
    ("2set",      "neuron_sdk_wrapper_v2_2set",      "pool_size = 2"),
    ("nset",      "neuron_sdk_wrapper_v2_nset",      "pool_size = nbThreads"),
    ("nplus1set", "neuron_sdk_wrapper_v2_nplus1set", "pool_size = nbThreads + 1"),
    ("n2set",     "neuron_sdk_wrapper_v2",            "pool_size = nbThreads * 2"),
]


# ── Worker function (runs in a subprocess) ────────────────────────────────────

def _worker(module_name: str, dla_path: str,
            iterations: int, nb_threads: int,
            backlog: int, warmup: int,
            result_q: Queue):
    """
    在獨立 subprocess 中載入指定的 neuron_sdk_wrapper 變體並執行 benchmark。
    結果以 dict 形式透過 Queue 傳回。
    """
    import threading

    # 動態 import 指定的 module variant
    try:
        mod = __import__(module_name)
        NeuronInference = mod.NeuronInference
    except ImportError as e:
        result_q.put({"error": str(e), "module": module_name})
        return

    try:
        model = NeuronInference(dla_path, nbThreads=nb_threads, backlog=backlog)
    except Exception as e:
        result_q.put({"error": f"Failed to init model: {e}", "module": module_name})
        return

    dummy_input = np.zeros(INPUT_SIZE_BYTES, dtype=np.uint8)

    # Warmup
    print(f"  [Warmup] {module_name}: {warmup} iters...")
    for i in range(warmup):
        model.enqueue(dummy_input, i)
        model.get_results()

    # 正式量測
    print(f"  [Run]    {module_name}: {iterations} iters...")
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

    fetch_thread = threading.Thread(target=fetcher, daemon=True)

    start_time = time.time()
    fetch_thread.start()

    for i in range(iterations):
        with lock:
            enqueue_times[i] = time.time()
        model.enqueue(dummy_input, i)

    fetch_thread.join()
    end_time = time.time()

    # EOS 清空
    try:
        model.enqueue(dummy_input, -1)
    except Exception:
        pass

    del model

    total_time     = end_time - start_time
    throughput_fps = iterations / total_time

    avg_ms   = statistics.mean(latencies_ms)   if latencies_ms else float("nan")
    p50_ms   = statistics.median(latencies_ms) if latencies_ms else float("nan")
    p95_ms   = (sorted(latencies_ms)[int(len(latencies_ms) * 0.95)]
                if len(latencies_ms) >= 20 else float("nan"))
    min_ms   = min(latencies_ms)               if latencies_ms else float("nan")
    max_ms   = max(latencies_ms)               if latencies_ms else float("nan")
    stdev_ms = (statistics.stdev(latencies_ms) if len(latencies_ms) >= 2
                else float("nan"))

    result_q.put({
        "module":         module_name,
        "total_time":     total_time,
        "throughput_fps": throughput_fps,
        "avg_ms":         avg_ms,
        "p50_ms":         p50_ms,
        "p95_ms":         p95_ms,
        "min_ms":         min_ms,
        "max_ms":         max_ms,
        "stdev_ms":       stdev_ms,
        "iterations":     iterations,
        "nb_threads":     nb_threads,
        "error":          None,
    })


# ── Per-variant runner ────────────────────────────────────────────────────────

def run_variant(label: str, module_name: str, description: str,
                dla_path: str, iterations: int, nb_threads: int,
                backlog: int, warmup: int) -> dict:
    """使用 subprocess 隔離每個 variant 的 C++ extension，避免 Type Register 衝突。"""
    print(f"\n{'─'*60}")
    print(f"  Variant : {label}  ({description})")
    print(f"  Module  : {module_name}")
    print(f"{'─'*60}")

    q = Queue()
    p = Process(
        target=_worker,
        args=(module_name, dla_path, iterations, nb_threads, backlog, warmup, q),
    )
    p.start()
    p.join()

    if p.exitcode != 0:
        return {"label": label, "module": module_name, "description": description,
                "error": f"subprocess exited with code {p.exitcode}"}

    result = q.get()
    result["label"]       = label
    result["description"] = description

    if result.get("error"):
        print(f"  [ERROR] {result['error']}")
    else:
        print(f"  Done. avg={result['avg_ms']:.2f}ms  fps={result['throughput_fps']:.2f}")

    return result


# ── Summary printer ───────────────────────────────────────────────────────────

def print_summary(results: list, nb_threads: int, dla_path: str,
                  iterations: int, warmup: int):
    print("\n" + "=" * 72)
    print("  POOL SIZE COMPARISON — FINAL SUMMARY")
    print(f"  Model      : {os.path.basename(dla_path)}")
    print(f"  nbThreads  : {nb_threads}")
    print(f"  Iterations : {iterations}  (warmup: {warmup})")
    print("=" * 72)

    # Header
    print(f"  {'Variant':<12} {'Description':<22} "
          f"{'Avg':>7} {'p50':>7} {'p95':>7} "
          f"{'Min':>7} {'Max':>7} {'Stdev':>7} {'FPS':>7}")
    print(f"  {'':─<12} {'':─<22} "
          f"{'(ms)':>7} {'(ms)':>7} {'(ms)':>7} "
          f"{'(ms)':>7} {'(ms)':>7} {'(ms)':>7} {'':>7}")

    ok_results = [r for r in results if not r.get("error")]
    err_results = [r for r in results if r.get("error")]

    for r in results:
        if r.get("error"):
            print(f"  {r['label']:<12} {'ERROR: ' + r['error']}")
            continue
        print(f"  {r['label']:<12} {r['description']:<22} "
              f"{r['avg_ms']:>7.2f} {r['p50_ms']:>7.2f} {r['p95_ms']:>7.2f} "
              f"{r['min_ms']:>7.2f} {r['max_ms']:>7.2f} {r['stdev_ms']:>7.2f} "
              f"{r['throughput_fps']:>7.2f}")

    print("=" * 72)

    # Relative comparison (vs 2set baseline)
    if len(ok_results) > 1:
        baseline = ok_results[0]
        print(f"\n  [Relative throughput vs {baseline['label']}]")
        for r in ok_results:
            rel = r["throughput_fps"] / baseline["throughput_fps"]
            bar = "+" * int((rel - 1.0) * 40) if rel > 1 else "-" * int((1.0 - rel) * 40)
            print(f"    {r['label']:<12}: {rel:+.3f}x  {bar}")
        print()


# ── CSV export ────────────────────────────────────────────────────────────────

def export_csv(results: list, csv_path: str, dla_path: str,
               nb_threads: int, iterations: int):
    from pathlib import Path
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    fields = ["label", "description", "module", "nb_threads",
              "avg_ms", "p50_ms", "p95_ms", "min_ms", "max_ms", "stdev_ms",
              "throughput_fps", "total_time", "iterations", "dla", "error"]
    rows = []
    for r in results:
        row = {k: r.get(k, "") for k in fields}
        row["dla"] = os.path.basename(dla_path)
        rows.append(row)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[CSV] Saved {len(rows)} rows -> {csv_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare 4 pool_size variants of neuron_sdk_wrapper_v2"
    )
    parser.add_argument("--model", "-m",
                        default=DEFAULT_MODEL, metavar="DLA_PATH",
                        help="DLA model file path")
    parser.add_argument("--iterations", "-n",
                        default=DEFAULT_ITERATIONS, type=int,
                        help=f"Measurement iterations (default: {DEFAULT_ITERATIONS})")
    parser.add_argument("--nb-threads",
                        default=DEFAULT_NB_THREADS, type=int,
                        help=f"NeuronRuntimeV2 worker threads (default: {DEFAULT_NB_THREADS})")
    parser.add_argument("--backlog",
                        default=DEFAULT_BACKLOG, type=int,
                        help=f"NeuronRuntimeV2 backlog (default: {DEFAULT_BACKLOG})")
    parser.add_argument("--warmup", "-w",
                        default=DEFAULT_WARMUP, type=int,
                        help=f"Warmup iterations (default: {DEFAULT_WARMUP})")
    parser.add_argument("--csv",
                        default=None, metavar="PATH",
                        help="Export results to CSV file")
    parser.add_argument("--variants",
                        default=None, metavar="LABEL,...",
                        help="Comma-separated subset of variants to run "
                             "(choices: 2set,nset,nplus1set,n2set). Default: all")
    return parser.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        sys.exit(1)

    # 篩選要跑的 variant
    variants_to_run = VARIANTS
    if args.variants:
        requested = set(args.variants.split(","))
        variants_to_run = [v for v in VARIANTS if v[0] in requested]
        if not variants_to_run:
            print(f"[ERROR] No matching variants for: {args.variants}")
            sys.exit(1)

    print("=" * 72)
    print("  POOL SIZE BENCHMARK")
    print(f"  Model      : {args.model}")
    print(f"  nbThreads  : {args.nb_threads}")
    print(f"  Iterations : {args.iterations}  (warmup: {args.warmup})")
    print(f"  Variants   : {', '.join(v[0] for v in variants_to_run)}")
    print("=" * 72)

    all_results = []
    for label, module_name, description in variants_to_run:
        result = run_variant(
            label       = label,
            module_name = module_name,
            description = description,
            dla_path    = args.model,
            iterations  = args.iterations,
            nb_threads  = args.nb_threads,
            backlog     = args.backlog,
            warmup      = args.warmup,
        )
        all_results.append(result)

    print_summary(all_results, args.nb_threads, args.model,
                  args.iterations, args.warmup)

    if args.csv:
        export_csv(all_results, args.csv, args.model,
                   args.nb_threads, args.iterations)
