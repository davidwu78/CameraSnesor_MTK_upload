"""
ArmNN Delegate Inference Benchmark: CPU vs GPU (原生環境)
=========================================================
參考: armnn_benchmark.ipynb / cpu_gpu_backend.md

硬體後端：
  - CPU : ArmNN Delegate backend=CpuAcc (ARM Cortex-A55, NEON)
  - GPU : ArmNN Delegate backend=GpuAcc (Mali-G57, OpenCL)

推論框架：
  TensorFlow Lite (tf.lite.Interpreter) + libarmnnDelegate.so

前置需求（依 cpu_gpu_backend.md）：
  1. /ArmNN-linux-aarch64/libarmnnDelegate.so 已存在
  2. export LD_LIBRARY_PATH=/ArmNN-linux-aarch64:$LD_LIBRARY_PATH
  3. /etc/OpenCL/vendors/libmali.icd 已設定（GPU 用）

執行方式：
  python3 evaluation/benchmark_armnn_cpu_gpu.py
"""

import os
import sys
import time
import json
import warnings
import numpy as np
from datetime import datetime

warnings.simplefilter("ignore")

# ─── 路徑設定 ──────────────────────────────────────────────────────────────────
ROOT_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT_DIR)

TFLITE_MODEL    = os.path.join(PROJECT_ROOT, "LayerSensing", "TrackNet",
                               "Tracknet1000", "weights", "best.tflite")
# 自動搜尋 delegate 位於根目錄或 delegate 子目錄下
ARMNN_DELEGATE  = "/ArmNN-linux-aarch64/delegate/libarmnnDelegate.so"
if not os.path.exists(ARMNN_DELEGATE):
    ARMNN_DELEGATE = "/ArmNN-linux-aarch64/libarmnnDelegate.so"

RESULT_JSON     = os.path.join(ROOT_DIR, "benchmark_armnn_cpu_gpu_result.json")

# ─── Benchmark 設定 ────────────────────────────────────────────────────────────
WARMUP_ITERS = 10
BENCH_ITERS  = 100

SEPARATOR = "=" * 60

# ─── 自動選用 TFLite 套件 ─────────────────────────────────────────────────────
# armnn_benchmark.ipynb 使用 tf.lite.experimental.load_delegate，
# 但原生環境若只裝 tflite-runtime 也可以 — 自動偵測。
try:
    import tensorflow as tf
    _load_delegate = tf.lite.experimental.load_delegate
    _Interpreter   = tf.lite.Interpreter
    TFLITE_PKG     = f"tensorflow {tf.__version__}"
except ImportError:
    import tflite_runtime.interpreter as _tflite_rt
    _load_delegate = _tflite_rt.load_delegate
    _Interpreter   = _tflite_rt.Interpreter
    import tflite_runtime
    TFLITE_PKG     = f"tflite_runtime {tflite_runtime.__version__}"


# ══════════════════════════════════════════════════════════════════════════════
# 環境前置檢查
# ══════════════════════════════════════════════════════════════════════════════

def preflight_check():
    """檢查必要檔案與環境變數是否就緒"""
    ok = True

    if not os.path.exists(TFLITE_MODEL):
        print(f"  [ERROR] TFLite model not found:\n         {TFLITE_MODEL}")
        ok = False

    if not os.path.exists(ARMNN_DELEGATE):
        print(f"  [ERROR] ArmNN delegate not found:\n         {ARMNN_DELEGATE}")
        print(f"  → 請依照 cpu_gpu_backend.md 步驟1 下載並解壓 ArmNN-linux-aarch64.tar.gz")
        ok = False

    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if "/ArmNN-linux-aarch64" not in ld:
        print(f"  [WARN] LD_LIBRARY_PATH 未包含 /ArmNN-linux-aarch64")
        print(f"  → 執行: export LD_LIBRARY_PATH=/ArmNN-linux-aarch64:$LD_LIBRARY_PATH")

    return ok


# ══════════════════════════════════════════════════════════════════════════════
# 載入 TFLite + ArmNN Delegate
# ══════════════════════════════════════════════════════════════════════════════

def load_interpreter(backend: str):
    """
    以指定的 ArmNN backend 建立 TFLite Interpreter。
    backend: 'CpuAcc' 或 'GpuAcc'
    回傳 (interpreter, input_details, output_details)
    自動使用已安裝的 tensorflow 或 tflite_runtime。
    """
    armnn_delegate = _load_delegate(
        library=ARMNN_DELEGATE,
        options={
            "backends": backend,
            "logging-severity": "fatal",   # 只顯示 fatal 錯誤，避免雜訊
        }
    )

    interpreter = _Interpreter(
        model_path=TFLITE_MODEL,
        experimental_delegates=[armnn_delegate]
    )
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    return interpreter, input_details, output_details


# ══════════════════════════════════════════════════════════════════════════════
# 單一 Backend Benchmark
# ══════════════════════════════════════════════════════════════════════════════

def run_benchmark(backend: str) -> dict:
    """
    對指定 backend 執行 warmup + benchmark，回傳結果 dict。
    """
    tag = f"CPU (CpuAcc)" if backend == "CpuAcc" else f"GPU (GpuAcc)"

    print(f"\n{SEPARATOR}")
    print(f"  {tag} — ArmNN Delegate / {backend}")
    print(SEPARATOR)
    print(f"  Model  : {os.path.basename(TFLITE_MODEL)}")
    print(f"  Warmup : {WARMUP_ITERS} iters")
    print(f"  Bench  : {BENCH_ITERS} iters")

    # ── 載入 interpreter ──────────────────────────────────────────────────────
    try:
        print(f"  Loading ArmNN delegate ({backend})...", flush=True)
        interpreter, input_details, output_details = load_interpreter(backend)
    except Exception as e:
        print(f"  ✗ Failed to load: {e}")
        return {"backend": tag, "status": str(e)}

    # 顯示模型資訊
    in_shape = input_details[0]["shape"].tolist()
    in_dtype = input_details[0]["dtype"].__name__
    print(f"  ✓ Delegate loaded — input shape: {in_shape}, dtype: {in_dtype}")

    # ── 準備 dummy input ──────────────────────────────────────────────────────
    dummy = np.random.rand(*in_shape).astype(input_details[0]["dtype"])

    # ── Warmup ────────────────────────────────────────────────────────────────
    print(f"  Warming up ({WARMUP_ITERS} iters)...", flush=True)
    interpreter.set_tensor(input_details[0]["index"], dummy)
    for _ in range(WARMUP_ITERS):
        interpreter.invoke()

    # ── Benchmark ─────────────────────────────────────────────────────────────
    print(f"  Benchmarking ({BENCH_ITERS} iters)...", flush=True)
    interpreter.set_tensor(input_details[0]["index"], dummy)

    t0 = time.perf_counter()
    for _ in range(BENCH_ITERS):
        interpreter.invoke()
    t1 = time.perf_counter()

    total_s  = t1 - t0
    avg_ms   = total_s / BENCH_ITERS * 1000
    fps      = BENCH_ITERS / total_s

    print(f"\n  ┌─────────────────────────────────┐")
    print(f"  │  Avg latency : {avg_ms:>8.2f} ms       │")
    print(f"  │  Throughput  : {fps:>8.2f} FPS      │")
    print(f"  └─────────────────────────────────┘")

    return {
        "backend"    : tag,
        "status"     : "OK",
        "iterations" : BENCH_ITERS,
        "total_ms"   : round(total_s * 1000, 2),
        "avg_ms"     : round(avg_ms, 2),
        "fps"        : round(fps, 2),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 主程式
# ══════════════════════════════════════════════════════════════════════════════

def main():
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n{'#'*60}")
    print(f"  ArmNN Delegate Benchmark: CPU vs GPU")
    print(f"  Platform : MediaTek Genio 700 (MT8188, aarch64)")
    print(f"  Time     : {timestamp}")
    print(f"  Delegate : {ARMNN_DELEGATE}")
    print(f"{'#'*60}")

    # 環境檢查
    if not preflight_check():
        sys.exit(1)

    print(f"\n  TFLite pkg : {TFLITE_PKG}")
    print(f"  NumPy      : {np.__version__}")

    results = []

    # ── ① CPU ─────────────────────────────────────────────────────────────────
    r = run_benchmark("CpuAcc")
    results.append(r)

    # ── ② GPU ─────────────────────────────────────────────────────────────────
    r = run_benchmark("GpuAcc")
    results.append(r)

    # ── 總結比較表 ────────────────────────────────────────────────────────────
    print(f"\n{SEPARATOR}")
    print(f"  {'SUMMARY':^56}")
    print(SEPARATOR)
    print(f"  {'Backend':<28} {'Avg (ms)':>10} {'FPS':>10}  Status")
    print(f"  {'-'*26} {'--------':>10} {'-----':>10}  ------")
    for r in results:
        if r.get("status") == "OK":
            print(f"  {r['backend']:<28} {r['avg_ms']:>10.2f} {r['fps']:>10.2f}  ✓")
        else:
            print(f"  {r['backend']:<28} {'—':>10} {'—':>10}  ✗ {r.get('status','')[:30]}")
    print(SEPARATOR)

    # ── 加速比（以 CPU 為基準）──────────────────────────────────────────────
    ok = [r for r in results if r.get("status") == "OK"]
    cpu_r = next((r for r in ok if "CPU" in r["backend"]), None)
    if cpu_r and len(ok) >= 2:
        print(f"\n  Speedup relative to CPU ({cpu_r['avg_ms']:.2f} ms):")
        for r in ok:
            ratio = cpu_r["avg_ms"] / r["avg_ms"]
            print(f"    {r['backend']:<28} {ratio:>6.2f}×")

    # ── JSON 結果輸出 ─────────────────────────────────────────────────────────
    payload = {
        "timestamp"    : timestamp,
        "platform"     : "MediaTek Genio 700 (MT8188)",
        "framework"    : "TFLite + ArmNN Delegate",
        "model"        : TFLITE_MODEL,
        "armnn_delegate": ARMNN_DELEGATE,
        "warmup_iters" : WARMUP_ITERS,
        "bench_iters"  : BENCH_ITERS,
        "results"      : results,
    }
    with open(RESULT_JSON, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved → {RESULT_JSON}")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
