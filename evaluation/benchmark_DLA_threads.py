import os
import sys
import time
import threading
import argparse
import numpy as np
from multiprocessing import Process, Queue

ROOT_DIR          = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT      = os.path.dirname(ROOT_DIR)
NEURON_MODULE_DIR = os.path.join(PROJECT_ROOT, "NeuronModule")
sys.path.append(NEURON_MODULE_DIR)

WEIGHTS_DIR      = os.path.join(PROJECT_ROOT, "LayerSensing", "TrackNet", "Tracknet1000", "weights")
DEFAULT_DLA      = "best_core1_relax_opt3.dla"
FRAMES_PER_BATCH = 10   # TrackNet1000 固定 10 幀為一個 Batch


# ── V1: 同步推論（單執行緒基準）──────────────────────────────────────────────
def _run_v1(dla_path, iterations, q_result):
    # 在 subprocess 內 import 避免 class name 衝突（與 benchmark_DLA_inference_time.py 相同）
    from neuron_sdk_wrapper import NeuronInference as NeuronInferenceV1

    print(f"\n[V1] Loading model ...")
    model = NeuronInferenceV1(dla_path)

    # 用 V1 的 API 取得真實 input_size，再傳給 V2 使用
    input_size  = model.get_input_byte_size()
    dummy_input = np.zeros(input_size, dtype=np.uint8)

    print("[V1] Warmup (10 iterations)...")
    for _ in range(10):
        model.load_data(dummy_input)
        model.inference()
        model.get_results()

    print(f"[V1] Running {iterations} iterations...")
    t0 = time.time()
    for _ in range(iterations):
        model.load_data(dummy_input)
        model.inference()
        model.get_results()
    t1 = time.time()

    total  = t1 - t0
    avg_ms = total / iterations * 1000
    fps    = iterations / total * FRAMES_PER_BATCH

    # 傳回 input_size 供主程式轉給後續 V2 測試
    q_result.put(("V1", 1, avg_ms, fps, input_size))
    del model


# ── V2: 異步推論（可配置 nbThreads）─────────────────────────────────────────
def _run_v2(dla_path, input_size, nb_threads, iterations, q_result):
    # 在 subprocess 內 import 避免 class name 衝突
    from neuron_sdk_wrapper_v2 import NeuronInference as NeuronInferenceV2

    dummy_input = np.zeros(input_size, dtype=np.uint8)

    print(f"\n[V2 nbThreads={nb_threads}] Loading model ...")
    model = NeuronInferenceV2(dla_path, nbThreads=nb_threads, backlog=2048)

    # Warmup：每次送入立即取回，避免 Buffer Pool 因為連續 enqueue 阻塞
    print(f"[V2 nbThreads={nb_threads}] Warmup (10 iterations)...")
    for i in range(10):
        model.enqueue(dummy_input, i)
        model.get_results()

    # 建立 fetcher 執行緒接收異步結果
    def fetcher():
        received = 0
        while received < iterations:
            req_id, res = model.get_results()
            if req_id != -1:
                received += 1

    fetch_thread = threading.Thread(target=fetcher)

    print(f"[V2 nbThreads={nb_threads}] Running {iterations} iterations...")
    t0 = time.time()
    fetch_thread.start()
    for i in range(iterations):
        model.enqueue(dummy_input, i)
    fetch_thread.join()
    t1 = time.time()

    total  = t1 - t0
    avg_ms = total / iterations * 1000
    fps    = iterations / total * FRAMES_PER_BATCH

    model.enqueue(dummy_input, -1)   # EOS signal
    del model

    q_result.put(("V2", nb_threads, avg_ms, fps, input_size))


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DLA Multi-Thread Benchmark: V1 vs V2 nbThreads={1,2,4,8}"
    )
    parser.add_argument("--dla",  default=DEFAULT_DLA,
                        help=f"DLA model filename (default: {DEFAULT_DLA})")
    parser.add_argument("--iter", type=int, default=300,
                        help="Iterations per test (default: 300)")
    args = parser.parse_args()

    dla_path = os.path.join(WEIGHTS_DIR, args.dla)
    if not os.path.exists(dla_path):
        print(f"[ERROR] Model not found: {dla_path}")
        sys.exit(1)

    print("=" * 58)
    print("  DLA Multi-Thread Benchmark")
    print(f"  Model     : {args.dla}")
    print(f"  Iterations: {args.iter}")
    print("=" * 58)

    results   = []
    input_size = None

    # ── Step 1: V1 baseline（同時取得 input_size）──────────────────────────
    # 使用 multiprocessing 隔離，避免 C++ extension 的 Type Register 衝突
    print("\n[Step 1/5] V1 sync inference ...")
    q = Queue()
    p = Process(target=_run_v1, args=(dla_path, args.iter, q))
    p.start()
    p.join()

    if p.exitcode == 0:
        sdk, nb, avg_ms, fps, input_size = q.get()
        results.append((sdk, nb, avg_ms, fps))
        print(f"[*] DLA actual input size: {input_size} bytes")
    else:
        print("[ERROR] V1 process failed. Cannot proceed without input_size.")
        sys.exit(1)

    print("=" * 50)

    # ── Steps 2-5: V2 with nbThreads = 1, 2, 4, 8 ─────────────────────────
    for step, nb in enumerate([1, 2, 4, 8], start=2):
        print(f"\n[Step {step}/5] V2 nbThreads={nb} ...")
        q = Queue()
        p = Process(target=_run_v2, args=(dla_path, input_size, nb, args.iter, q))
        p.start()
        p.join()

        if p.exitcode == 0:
            sdk, nb_res, avg_ms, fps, _ = q.get()
            results.append((sdk, nb_res, avg_ms, fps))
        else:
            print(f"[ERROR] V2 nbThreads={nb} process failed.")
            results.append(("V2", nb, float("nan"), float("nan")))

        print("=" * 50)

    # ── Summary Table ──────────────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("  RESULTS SUMMARY")
    print(f"  Model     : {args.dla}")
    print(f"  Iterations: {args.iter}  |  Input: {input_size} bytes")
    print("=" * 58)
    print(f"{'SDK':<6} {'nbThreads':>10} {'Avg ms/batch':>15} {'FPS (frames/s)':>15}")
    print("-" * 58)
    for (sdk, nb, avg_ms, fps) in results:
        print(f"{sdk:<6} {nb:>10} {avg_ms:>15.2f} {fps:>15.2f}")
    print("=" * 58)
