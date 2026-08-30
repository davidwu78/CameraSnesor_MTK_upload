#!/usr/bin/env python3
"""
Sensing Layer Pipeline Latency Analyzer
========================================
解析 ImageBufferPredictor_v2 的 log 輸出，統計 Sensing Layer 各階段延遲。

量測範圍（Sensing Layer）：
  Preprocess (Pad/Stack/Median/Math) -> DLA Inference -> Postprocess

不包含 Camera Layer 的 image_buffer 等待時間。

Usage:
    # 從 log 檔案分析
    python3 evaluation/analyze_sensing_pipeline.py --log run.log

    # 即時 pipe 分析（邊跑邊解析，Ctrl+C 結束後印報告）
    docker logs -f camerasensor_dev_env 2>&1 | tee run.log | \\
        python3 evaluation/analyze_sensing_pipeline.py --stdin

    # 同時輸出 CSV
    python3 evaluation/analyze_sensing_pipeline.py --log run.log \\
        --csv evaluation/results/sensing_latency.csv

收集 log 建議流程：
    1. docker compose up -d
    2. python3 evaluation/trigger_inference.py --action start
    3. docker logs -f camerasensor_dev_env 2>&1 | tee run.log   # 另開 terminal
    4. 跑完後 Ctrl+C 停止 docker logs
    5. python3 evaluation/trigger_inference.py --action stop
    6. python3 evaluation/analyze_sensing_pipeline.py --log run.log --csv evaluation/results/sensing_latency.csv
    i.e., python3 evaluation/analyze_sensing_pipeline.py \
    --log evaluation/results/run_20260818_175246.log
"""

import re
import sys
import csv
import argparse
import statistics
from pathlib import Path
from datetime import datetime


# ── Log pattern matching ──────────────────────────────────────────────────────

PAT_FPS   = re.compile(r'\[Sensing Layer\] FPS: ([\d.]+)')
PAT_QUEUE = re.compile(r'\[Queue\] InferQ: (\d+) \| ResultQ: (\d+)')
PAT_TOTAL = re.compile(r'\[Pipeline Latency \(ms\)\] Total: ([\d.]+)')

# 支援 [OCL-GPU] 與 [CPU-Numba] 兩種標籤
# Log 格式：  -> Preprocess [OCL-GPU]: 74.30 (Pad:39.8, Stack:3.6, Median:31.0, Math:0.0)
PAT_PRE = re.compile(
    r'->\s*Preprocess(?:\s*\[[^\]]+\])?\s*:\s*([\d.]+)\s*'
    r'\(Pad:([\d.]+),\s*Stack:([\d.]+),\s*Median:([\d.]+),\s*Math:([\d.]+)\)'
)
PAT_PRE_MODE = re.compile(r'->\s*Preprocess\s*\[([^\]]+)\]')
PAT_DLA  = re.compile(r'->\s*DLA Inference:\s*([\d.]+)')
PAT_POST = re.compile(r'->\s*Postprocess:\s*([\d.]+)')


# ── Parser ────────────────────────────────────────────────────────────────────

def parse_stream(lines):
    """
    逐行解析 log，每遇到一個完整的 '===...===' 結尾區塊就 yield 一筆 record。
    """
    current = {}

    for line in lines:
        line = line.rstrip()

        if m := PAT_FPS.search(line):
            current['fps'] = float(m.group(1))
        elif m := PAT_QUEUE.search(line):
            current['infer_q']  = int(m.group(1))
            current['result_q'] = int(m.group(2))
        elif m := PAT_TOTAL.search(line):
            current['pipeline_total'] = float(m.group(1))
        elif m := PAT_PRE.search(line):
            current['pre_total']  = float(m.group(1))
            current['pre_pad']    = float(m.group(2))
            current['pre_stack']  = float(m.group(3))
            current['pre_median'] = float(m.group(4))
            current['pre_math']   = float(m.group(5))
            if mm := PAT_PRE_MODE.search(line):
                current['pre_mode'] = mm.group(1)
            else:
                current['pre_mode'] = 'unknown'
        elif m := PAT_DLA.search(line):
            current['dla'] = float(m.group(1))
        elif m := PAT_POST.search(line):
            current['post'] = float(m.group(1))
        elif '==' * 10 in line and len(current) >= 7:
            yield current
            current = {}


# ── Statistics ────────────────────────────────────────────────────────────────

def percentile(data, p):
    if not data:
        return float('nan')
    s = sorted(data)
    idx = int(len(s) * p / 100)
    return s[min(idx, len(s) - 1)]


def stats_row(label, values, unit='ms'):
    if not values:
        return f"  {label:<38s}: (no data)"
    mean = statistics.mean(values)
    p50  = statistics.median(values)
    p95  = percentile(values, 95)
    p99  = percentile(values, 99)
    vmax = max(values)
    return (f"  {label:<38s}: "
            f"mean={mean:7.2f}  p50={p50:7.2f}  p95={p95:7.2f}  p99={p99:7.2f}  max={vmax:7.2f}  [{unit}]")


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(records):
    if not records:
        print("[!] No valid records found. Check log format.")
        return

    def col(key):
        return [r[key] for r in records if key in r]

    n = len(records)
    modes = set(col('pre_mode'))
    mode_str = ', '.join(sorted(modes)) if modes else 'unknown'

    print()
    print("=" * 75)
    print("  Sensing Layer Pipeline Latency Report")
    print(f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Windows    : {n} x 1s")
    print(f"  Preprocess : {mode_str}")
    print("=" * 75)

    print("\n[Throughput]")
    fps_vals = col('fps')
    if fps_vals:
        print(f"  {'FPS':<38s}: mean={statistics.mean(fps_vals):7.2f}  "
              f"min={min(fps_vals):7.2f}  max={max(fps_vals):7.2f}  [frames/s]")

    print("\n[Pipeline Latency (ms)]  -- Sensing Layer only, excludes camera buffer wait")
    print(stats_row("Total Pipeline",               col('pipeline_total')))
    print(stats_row("  Preprocess (total)",         col('pre_total')))
    print(stats_row("    L Pad/Resize (CPU)",       col('pre_pad')))
    print(stats_row("    L Stack (numpy)",          col('pre_stack')))
    print(stats_row("    L Median (OCL or Numba)",  col('pre_median')))
    print(stats_row("    L Math diff+norm",         col('pre_math')))
    print(stats_row("  DLA Inference (*)",          col('dla')))
    print(stats_row("  Postprocess (NMS)",          col('post')))
    print()
    print("  (*) DLA Inference = window_duration_ms / results_received")
    print("      反映吞吐量倒數，不受 ImageBuffer FPS 直接影響。")
    print("      但若 FPS 極低導致同一秒內結果數<5，數值會偏高，請配合 FPS 欄位判斷。")

    print("\n[Queue Pressure]")
    print(stats_row("InferQ depth",   col('infer_q'),  unit='items'))
    print(stats_row("ResultQ depth",  col('result_q'), unit='items'))

    dla_mean  = statistics.mean(col('dla'))       if col('dla')       else 0
    pre_mean  = statistics.mean(col('pre_total')) if col('pre_total') else 0
    post_mean = statistics.mean(col('post'))      if col('post')      else 0
    total     = pre_mean + dla_mean + post_mean

    print("\n[Stage Breakdown (%)]")
    if total > 0:
        print(f"  Preprocess  : {pre_mean/total*100:5.1f}%  ({pre_mean:.2f} ms)")
        print(f"  DLA         : {dla_mean/total*100:5.1f}%  ({dla_mean:.2f} ms)")
        print(f"  Postprocess : {post_mean/total*100:5.1f}%  ({post_mean:.2f} ms)")

    print("\n[Bottleneck Heuristic]")
    avg_infer_q  = statistics.mean(col('infer_q'))  if col('infer_q')  else 0
    avg_result_q = statistics.mean(col('result_q')) if col('result_q') else 0

    issues = []
    if avg_infer_q > 50:
        issues.append("  W InferQ consistently deep -> Preprocess bottleneck (DLA faster than pre)")
    if avg_result_q > 50:
        issues.append("  W ResultQ consistently deep -> Postprocess bottleneck")
    if dla_mean > 40:
        issues.append(f"  W DLA avg {dla_mean:.1f}ms > 40ms -> consider increasing nbThreads")
    if pre_mean > dla_mean * 1.5:
        issues.append(f"  W Preprocess ({pre_mean:.1f}ms) >> DLA ({dla_mean:.1f}ms) -> preprocessing bottleneck")
    if not issues:
        issues.append("  OK No obvious bottleneck detected.")
    for msg in issues:
        print(msg)

    print("=" * 75)
    print()


# ── CSV export ────────────────────────────────────────────────────────────────

FIELDNAMES = [
    'window_idx', 'fps', 'pre_mode',
    'pipeline_total', 'pre_total', 'pre_pad', 'pre_stack', 'pre_median', 'pre_math',
    'dla', 'post',
    'infer_q', 'result_q',
]


def export_csv(records, csv_path):
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction='ignore')
        writer.writeheader()
        for i, r in enumerate(records):
            row = {'window_idx': i, **r}
            writer.writerow(row)
    print(f"[CSV] Exported {len(records)} rows -> {csv_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Sensing Layer Pipeline Latency Analyzer for ImageBufferPredictor_v2',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 從已儲存的 log 分析
  python3 evaluation/analyze_sensing_pipeline.py --log run.log

  # 即時 pipe（Ctrl+C 後印報告）
  docker logs -f camerasensor_dev_env 2>&1 | tee run.log |
      python3 evaluation/analyze_sensing_pipeline.py --stdin

  # 儲存 log + 輸出 CSV
  python3 evaluation/analyze_sensing_pipeline.py \\
      --log run.log --csv evaluation/results/sensing_latency.csv
"""
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--log',   metavar='FILE',  help='Path to log file')
    src.add_argument('--stdin', action='store_true', help='Read from stdin (pipe mode)')

    parser.add_argument('--csv', metavar='FILE',
                        help='Export per-window data to CSV')
    args = parser.parse_args()

    if args.stdin:
        lines = sys.stdin
    else:
        path = Path(args.log)
        if not path.exists():
            print(f"[Error] File not found: {path}")
            sys.exit(1)
        lines = path.read_text().splitlines()

    records = list(parse_stream(lines))

    print_report(records)

    if args.csv:
        export_csv(records, args.csv)


if __name__ == '__main__':
    main()
