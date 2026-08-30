#!/usr/bin/env python3
"""
Neuron Module V2 — 24 小時持續推論壓力測試
============================================
持續推論（不中斷），每秒統計完成的 batch 數（throughput），
反推每個 batch 平均花費多少 ms。
每 10 分鐘輸出一次統計摘要。

架構：
  - subprocess 隔離 C++ extension（避免型別衝突）
  - subprocess 內部：
      producer_thread  : 無限 enqueue
      consumer_thread  : get_results 計數
      reporter_thread  : 每 1 秒統計、每 10 分鐘輸出摘要

每秒記錄：
  completed_count      當秒完成的 batch 數
  throughput_fps       = count / elapsed（該秒實際時長）
  avg_ms_per_batch     = 1000 / throughput_fps

每 10 分鐘摘要：
  mean/std/min/max avg_ms, 總 batch 數

Usage:
    python3 evaluation/stress_test_v2_inference.py
    python3 evaluation/stress_test_v2_inference.py --duration 86400 --report-interval 600
    python3 evaluation/stress_test_v2_inference.py --output-dir evaluation/results
"""

import os
import sys
import time
import json
import signal
import argparse
import threading
import statistics
from pathlib import Path
from datetime import datetime, timezone
from multiprocessing import Process, Queue

ROOT_DIR          = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT      = os.path.dirname(ROOT_DIR)
NEURON_MODULE_DIR = os.path.join(PROJECT_ROOT, "NeuronModule")
WEIGHTS_DIR       = os.path.join(PROJECT_ROOT, "LayerSensing", "TrackNet", "Tracknet1000", "weights")

DLA_MODEL   = "best_core1_relax_opt3.dla"
WARMUP_ITERS = 20   # warmup 次數
NB_THREADS   = 4    # V2 thread 數
BACKLOG      = 2048  # V2 backlog

sys.path.append(NEURON_MODULE_DIR)


# ── 取得 input_size（透過 V1，隔離 C++ extension）────────────────────────────

def _get_input_size_worker(dla_path: str, q: Queue):
    try:
        from neuron_sdk_wrapper import NeuronInference as V1
        model = V1(dla_path)
        size = model.get_input_byte_size()
        del model
        q.put({"ok": True, "size": size})
    except Exception as e:
        q.put({"ok": False, "error": str(e)})


def get_input_size(dla_path: str) -> int:
    q = Queue()
    p = Process(target=_get_input_size_worker, args=(dla_path, q))
    p.start()
    p.join(timeout=60)
    if q.empty():
        raise RuntimeError(f"無法取得 input_size，exitcode={p.exitcode}")
    result = q.get()
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result["size"]


# ── 持續推論 worker（在子程序執行）────────────────────────────────────────────

def _continuous_worker(dla_path: str, input_size: int,
                       duration_sec: int, report_interval_sec: int,
                       jsonl_path: str, log_path: str,
                       ready_q: Queue):
    """
    子程序主函式：
      1. 載入 V2 模型
      2. Warmup
      3. 啟動 producer / consumer / reporter 執行緒
      4. 持續執行 duration_sec 秒後優雅退出
    """
    import numpy as np
    from neuron_sdk_wrapper_v2 import NeuronInference as V2

    # ── 日誌工具（在子程序內）
    log_f   = open(log_path,   "a", encoding="utf-8", buffering=1)
    jsonl_f = open(jsonl_path, "a", encoding="utf-8", buffering=1)

    def _log(msg: str):
        ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")

    def _record(data: dict):
        jsonl_f.write(json.dumps(data, ensure_ascii=False) + "\n")

    # ── 載入模型
    try:
        model = V2(dla_path, nbThreads=NB_THREADS, backlog=BACKLOG)
    except Exception as e:
        ready_q.put({"ok": False, "error": str(e)})
        return

    dummy_input = np.zeros(input_size, dtype=np.uint8)

    # ── Warmup
    _log(f"Warmup ({WARMUP_ITERS} iterations)…")
    for i in range(WARMUP_ITERS):
        model.enqueue(dummy_input, i)
        model.get_results()
    _log("Warmup 完成，開始持續推論")

    ready_q.put({"ok": True})

    # ── 共用狀態
    stop_event  = threading.Event()
    lock        = threading.Lock()
    second_counts: list[int] = []     # 每秒完成數（滑動buffer，10分鐘週期內）
    req_id_counter = [0]

    # ── Producer：無限 enqueue
    def producer():
        while not stop_event.is_set():
            with lock:
                rid = req_id_counter[0]
                req_id_counter[0] = (rid + 1) % (2 ** 30)
            model.enqueue(dummy_input, rid)

    # ── Consumer：get_results 並計數
    completed_this_second = [0]

    def consumer():
        while not stop_event.is_set():
            req_id, _res = model.get_results()
            if req_id != -1:
                with lock:
                    completed_this_second[0] += 1

    # ── Reporter：每 1 秒統計，每 report_interval_sec 秒輸出摘要
    def reporter():
        test_start    = time.monotonic()
        test_end      = test_start + duration_sec
        last_report_t = test_start
        period_fps_list: list[float] = []   # 本週期各秒 fps
        total_batches = 0
        elapsed_sec   = 0

        while not stop_event.is_set():
            tick_start = time.monotonic()
            time.sleep(1.0)
            tick_end   = time.monotonic()
            elapsed_sec += 1
            actual_dt  = tick_end - tick_start    # 實際 tick 時長（補償誤差）

            with lock:
                count = completed_this_second[0]
                completed_this_second[0] = 0

            total_batches += count
            fps    = count / actual_dt if actual_dt > 0 else 0.0
            avg_ms = (actual_dt / count * 1000) if count > 0 else float("inf")

            period_fps_list.append(fps)

            # 每秒寫入 JSONL
            now_utc = datetime.now(timezone.utc).isoformat()
            _record({
                "type":          "second",
                "timestamp_utc": now_utc,
                "elapsed_sec":   elapsed_sec,
                "completed":     count,
                "fps":           round(fps, 3),
                "avg_ms":        round(avg_ms, 4) if avg_ms != float("inf") else None,
            })

            # 每 report_interval_sec 輸出摘要
            now_t = time.monotonic()
            since_report = now_t - last_report_t
            if since_report >= report_interval_sec or (now_t >= test_end):
                valid_fps = [f for f in period_fps_list if f > 0]
                if valid_fps:
                    mean_fps  = statistics.mean(valid_fps)
                    std_fps   = statistics.stdev(valid_fps) if len(valid_fps) > 1 else 0.0
                    min_fps   = min(valid_fps)
                    max_fps   = max(valid_fps)
                    mean_ms   = 1000 / mean_fps if mean_fps > 0 else float("inf")
                    min_ms    = 1000 / max_fps  if max_fps  > 0 else float("inf")
                    max_ms    = 1000 / min_fps  if min_fps  > 0 else float("inf")
                else:
                    mean_fps = std_fps = min_fps = max_fps = 0.0
                    mean_ms  = min_ms  = max_ms  = float("inf")

                elapsed_h = elapsed_sec / 3600
                rem_h     = max(0, duration_sec - elapsed_sec) / 3600
                _log(
                    f"{'─'*62}\n"
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"已執行 {elapsed_h:.2f}h | 剩餘 {rem_h:.2f}h\n"
                    f"  本期 ({len(period_fps_list)}s):\n"
                    f"    throughput  mean={mean_fps:.2f}fps  std={std_fps:.2f}  "
                    f"min={min_fps:.2f}  max={max_fps:.2f}\n"
                    f"    avg_ms      mean={mean_ms:.3f}ms  "
                    f"min={min_ms:.3f}ms  max={max_ms:.3f}ms\n"
                    f"  累積總 batch 數 : {total_batches:,}"
                )

                # 摘要寫入 JSONL
                _record({
                    "type":           "summary_10min",
                    "timestamp_utc":  now_utc,
                    "elapsed_sec":    elapsed_sec,
                    "period_sec":     len(period_fps_list),
                    "total_batches":  total_batches,
                    "fps_mean":       round(mean_fps, 4),
                    "fps_std":        round(std_fps, 4),
                    "fps_min":        round(min_fps, 4),
                    "fps_max":        round(max_fps, 4),
                    "avg_ms_mean":    round(mean_ms, 4) if mean_ms != float("inf") else None,
                    "avg_ms_min":     round(min_ms, 4)  if min_ms  != float("inf") else None,
                    "avg_ms_max":     round(max_ms, 4)  if max_ms  != float("inf") else None,
                })

                period_fps_list.clear()
                last_report_t = now_t

            # 時間到，通知停止
            if time.monotonic() >= test_end:
                stop_event.set()

    # ── 啟動執行緒
    t_prod = threading.Thread(target=producer, name="producer", daemon=True)
    t_cons = threading.Thread(target=consumer, name="consumer", daemon=True)
    t_rep  = threading.Thread(target=reporter, name="reporter", daemon=True)

    t_prod.start()
    t_cons.start()
    t_rep.start()

    # 等待 reporter 完成（它負責計時）
    t_rep.join()
    stop_event.set()

    # 發送 EOS 讓 consumer 解除 get_results 阻塞
    try:
        model.enqueue(dummy_input, -1)
    except Exception:
        pass

    _log("推論完成，正在關閉…")
    del model
    log_f.close()
    jsonl_f.close()


# ── 主程式 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Neuron Module V2 — 24 小時持續推論壓力測試"
    )
    parser.add_argument(
        "--duration", type=int, default=86400,
        help="總測試時間（秒），預設 86400（24 小時）"
    )
    parser.add_argument(
        "--report-interval", type=int, default=600,
        help="摘要輸出間隔（秒），預設 600（10 分鐘）"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="輸出目錄（預設：evaluation/results）"
    )
    args = parser.parse_args()

    # 輸出路徑
    out_dir = Path(args.output_dir) if args.output_dir else Path(ROOT_DIR) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ts_str    = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = str(out_dir / f"stress_v2_{ts_str}.log")
    jsonl_path = str(out_dir / f"stress_v2_{ts_str}.jsonl")

    # 開頭 banner（寫在 log 裡）
    with open(log_path, "a") as f:
        banner = (
            f"{'='*65}\n"
            f"Neuron Module V2 持續推論壓力測試\n"
            f"模型           : {DLA_MODEL}\n"
            f"V2 threads     : {NB_THREADS}   backlog: {BACKLOG}\n"
            f"測試時長       : {args.duration}s ({args.duration/3600:.1f}h)\n"
            f"摘要間隔       : {args.report_interval}s ({args.report_interval/60:.0f}min)\n"
            f"開始時間       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Log            : {log_path}\n"
            f"JSONL          : {jsonl_path}\n"
            f"{'='*65}\n"
        )
        print(banner, flush=True)
        f.write(banner)

    # 模型路徑
    dla_path = os.path.join(WEIGHTS_DIR, DLA_MODEL)
    if not os.path.exists(dla_path):
        print(f"[ERROR] 找不到模型：{dla_path}")
        sys.exit(1)

    # 取得 input_size
    print("取得模型 input size（via V1）…")
    try:
        input_size = get_input_size(dla_path)
        print(f"Input size : {input_size} bytes")
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    # 啟動持續推論子程序
    ready_q = Queue()
    p = Process(
        target=_continuous_worker,
        args=(dla_path, input_size,
              args.duration, args.report_interval,
              jsonl_path, log_path,
              ready_q),
        name="v2_continuous_worker"
    )
    p.start()

    # 等待 warmup 完成
    result = ready_q.get(timeout=120)
    if not result["ok"]:
        print(f"[ERROR] Worker 啟動失敗：{result['error']}")
        p.terminate()
        sys.exit(1)

    # Graceful shutdown on SIGINT / SIGTERM
    def _handle_signal(sig, frame):
        print(f"\n[SIGNAL] 收到中斷，正在等待子程序結束…")
        p.terminate()
        p.join(timeout=10)
        sys.exit(0)

    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # 等待子程序結束
    p.join()
    print(f"\n完成。結果：\n  Log  : {log_path}\n  JSONL: {jsonl_path}")


if __name__ == "__main__":
    main()
