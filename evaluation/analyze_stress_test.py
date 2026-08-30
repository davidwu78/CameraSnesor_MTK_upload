#!/usr/bin/env python3
"""
V2 Inference Stress Test Result Analyzer
==========================================
分析 stress_test_v2_inference.py 輸出的 JSONL，
產生適合論文使用的白底高品質圖表。

圖表 1：折線圖 — 推論效能隨時間變化
圖表 2：統計摘要圖 — 箱型圖 + 分布

Note: fps 須 *10 修正（每秒完成數 * 10，因模型原始設計以 10fps 為單位）

Usage:
    python3 evaluation/analyze_stress_test.py

    # 指定路徑
    python3 evaluation/analyze_stress_test.py \
        --jsonl evaluation/results/stress_v2_20260727_132107.jsonl \
        --output-dir evaluation/results
"""

import json
import argparse
import statistics
from pathlib import Path
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── 論文用字體與樣式設定 ─────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        "#DDDDDD",
    "grid.linewidth":    0.8,
})

FPS_CORRECTION = 10   # fps 須乘以 10 修正


# ── 載入資料 ─────────────────────────────────────────────────────────────────

def load_jsonl(path: Path):
    """載入 JSONL，分別回傳 second 記錄和 summary 記錄。
    每筆記錄附上解析後的 datetime 物件 (_ts)。
    """
    seconds, summaries = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # 解析 timestamp_utc 為 datetime
            ts_str = rec.get("timestamp_utc", "")
            try:
                rec["_ts"] = datetime.fromisoformat(ts_str)
            except (ValueError, TypeError):
                rec["_ts"] = None
            if rec.get("type") == "second":
                seconds.append(rec)
            elif rec.get("type") == "summary_10min":
                summaries.append(rec)
    return seconds, summaries


# ── 圖表 1：折線圖（時間序列，使用 10 分鐘摘要資料）────────────────────────

def plot_timeseries(summaries: list[dict], seconds: list[dict], out_path: Path):
    """
    折線圖：顯示 24 小時期間的推論效能變化趨勢。
    X 軸使用 timestamp_utc 相對於測試開始時間。
    - 實線：各 10 分鐘窗口的 mean
    - 帶狀區域：overall mean ± overall std dev（從全部每秒資料計算）
    - 虛線：overall mean
    """
    # 從每秒資料計算真實 overall mean & std dev（與 statistics 圖相同資料來源）
    fps_all_secs = [r["fps"] * FPS_CORRECTION for r in seconds if r.get("fps", 0) > 0]
    ms_all_secs  = [r["avg_ms"] for r in seconds if r.get("avg_ms") is not None]
    true_fps_mean = statistics.mean(fps_all_secs)
    true_fps_std  = statistics.stdev(fps_all_secs)
    true_ms_mean  = statistics.mean(ms_all_secs)
    true_ms_std   = statistics.stdev(ms_all_secs)

    # 以第一筆 second 記錄的 timestamp 為 t0
    t0 = seconds[0]["_ts"]

    def _to_hours(rec):
        ts = rec.get("_ts")
        if ts is None:
            return None
        return (ts - t0).total_seconds() / 3600

    hours    = [_to_hours(s) for s in summaries]
    fps_mean = [s["fps_mean"] * FPS_CORRECTION for s in summaries]
    avg_ms   = [s["avg_ms_mean"] for s in summaries]

    x_max = max(h for h in hours if h is not None) + 0.2

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), facecolor="white",
                             gridspec_kw={"hspace": 0.45})

    def _set_xaxis(ax):
        ax.set_xlim(0, x_max)
        ax.set_xlabel("Elapsed Time (hours)")
        ax.xaxis.set_major_locator(ticker.MultipleLocator(4))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))

    # ── 上圖：FPS ────────────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.fill_between(hours,
                     [true_fps_mean - true_fps_std] * len(hours),
                     [true_fps_mean + true_fps_std] * len(hours),
                     alpha=0.22, color="#2563EB", label="Overall mean ± std dev")
    ax1.plot(hours, fps_mean, color="#2563EB", linewidth=1.8,
             label="Mean FPS (10-min window)", zorder=3)
    ax1.axhline(true_fps_mean, color="#2563EB", linewidth=1.0,
                linestyle="--", alpha=0.65,
                label=f"Overall mean = {true_fps_mean:.2f} FPS")

    ax1.set_ylabel("Throughput (FPS)")
    ax1.set_title("Neuron Module V2 Inference Throughput over 24-Hour Stress Test",
                  fontweight="bold", pad=10)
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f"))
    y_margin = true_fps_std * 4
    ax1.set_ylim(true_fps_mean - y_margin, true_fps_mean + y_margin)
    _set_xaxis(ax1)

    # ── 下圖：avg_ms ─────────────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.fill_between(hours,
                     [true_ms_mean - true_ms_std] * len(hours),
                     [true_ms_mean + true_ms_std] * len(hours),
                     alpha=0.22, color="#16A34A", label="Overall mean ± std dev")
    ax2.plot(hours, avg_ms, color="#16A34A", linewidth=1.8,
             label="Mean latency (10-min window)", zorder=3)
    ax2.axhline(true_ms_mean, color="#16A34A", linewidth=1.0,
                linestyle="--", alpha=0.65,
                label=f"Overall mean = {true_ms_mean:.2f} ms")

    ax2.set_ylabel("Avg Inference Latency (ms)")
    ax2.set_title("Neuron Module V2 Inference Latency over 24-Hour Stress Test",
                  fontweight="bold", pad=10)
    ax2.legend(loc="upper right", framealpha=0.9)
    y_margin2 = true_ms_std * 4
    ax2.set_ylim(true_ms_mean - y_margin2, true_ms_mean + y_margin2)
    _set_xaxis(ax2)

    fig.patch.set_facecolor("white")
    plt.savefig(out_path, dpi=200, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[OK] 折線圖儲存：{out_path}")



# ── 圖表 2：統計摘要（箱型圖 + 直方圖，2 行 × 2 列）──────────────────────

def plot_statistics(seconds: list[dict], out_path: Path):
    """
    統計圖：箱型圖 + 直方圖（2×2），無嵌入文字。
    文字統計由 print_statistics() 單獨輸出至終端。
    """
    fps_all = [s["fps"] * FPS_CORRECTION for s in seconds if s["fps"] > 0]
    ms_all  = [s["avg_ms"] for s in seconds if s.get("avg_ms") is not None]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="white",
                             gridspec_kw={"hspace": 0.45, "wspace": 0.30})
    fig.suptitle("Neuron Module V2 Inference Performance Statistics — 24-Hour Stress Test",
                 fontsize=13, fontweight="bold", y=0.99)

    ax_fps_box, ax_fps_hist = axes[0]
    ax_ms_box,  ax_ms_hist  = axes[1]

    def _boxplot(ax, data, color, ylabel, title):
        ax.boxplot(data, patch_artist=True, widths=0.5,
                   medianprops={"color": "black", "linewidth": 2.0},
                   boxprops={"facecolor": color, "alpha": 0.65},
                   whiskerprops={"linewidth": 1.5},
                   capprops={"linewidth": 1.5},
                   flierprops={"marker": "o", "markersize": 2.5,
                               "alpha": 0.35, "color": color})
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([])

    def _histogram(ax, data, color, xlabel, title, bins=60):
        ax.hist(data, bins=bins, color=color, alpha=0.72,
                edgecolor="white", linewidth=0.4)
        mean_v = statistics.mean(data)
        ax.axvline(mean_v, color="#111111", linewidth=1.6, linestyle="--",
                   label=f"Mean = {mean_v:.2f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count (seconds)")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=9, framealpha=0.85)

    _boxplot(ax_fps_box, fps_all, "#2563EB",
             "Throughput (FPS)", "FPS Distribution\n(Box Plot)")
    _histogram(ax_fps_hist, fps_all, "#2563EB",
               "FPS", "FPS Distribution\n(Histogram)")

    _boxplot(ax_ms_box, ms_all, "#16A34A",
             "Latency (ms)", "Latency Distribution\n(Box Plot)")
    _histogram(ax_ms_hist, ms_all, "#16A34A",
               "ms", "Latency Distribution\n(Histogram)")

    fig.patch.set_facecolor("white")
    plt.savefig(out_path, dpi=200, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[OK] 統計圖儲存：{out_path}")


def print_statistics(seconds: list[dict]):
    """將詳細統計數字輸出至終端（不嵌入圖片）。"""
    fps_all = [s["fps"] * FPS_CORRECTION for s in seconds if s["fps"] > 0]
    ms_all  = [s["avg_ms"] for s in seconds if s.get("avg_ms") is not None]

    def _fmt(data, unit):
        q1, q3 = np.percentile(data, 25), np.percentile(data, 75)
        return (
            f"  Samples : {len(data):,}\n"
            f"  Mean    : {statistics.mean(data):.3f} {unit}\n"
            f"  Std Dev : {statistics.stdev(data):.3f} {unit}\n"
            f"  Q1(25%) : {q1:.3f} {unit}\n"
            f"  Median  : {statistics.median(data):.3f} {unit}\n"
            f"  Q3(75%) : {q3:.3f} {unit}\n"
            f"  Max     : {max(data):.3f} {unit}\n"
            f"  IQR     : {q3 - q1:.3f} {unit}"
        )

    print("\n" + "═" * 52)
    print(" Neuron Module V2 — 24-Hour Stress Test Statistics")
    print("═" * 52)
    print("\n[Throughput (FPS)]")
    print(_fmt(fps_all, "FPS"))
    print("\n[Inference Latency (ms)]")
    print(_fmt(ms_all, "ms"))
    print("═" * 52 + "\n")


# ── 主程式 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Neuron Module V2 Stress Test Result Analyzer — 產生論文用圖表"
    )
    parser.add_argument(
        "--jsonl", type=str,
        default="evaluation/results/stress_v2_20260727_132107.jsonl",
        help="JSONL 日誌路徑"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="圖表輸出目錄（預設：JSONL 同目錄）"
    )
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl)
    if not jsonl_path.exists():
        print(f"[ERROR] 找不到檔案：{jsonl_path}")
        return

    out_dir = Path(args.output_dir) if args.output_dir else jsonl_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = jsonl_path.stem   # e.g. stress_v2_20260727_132107

    print(f"[INFO] 載入 {jsonl_path} …")
    seconds, summaries = load_jsonl(jsonl_path)
    print(f"[INFO] 每秒記錄：{len(seconds):,} 筆  |  10分鐘摘要：{len(summaries)} 筆")

    if not summaries:
        print("[ERROR] 沒有 summary_10min 記錄，無法繪圖")
        return

    # 圖表 1：時間序列
    plot_timeseries(summaries, seconds, out_dir / f"{stem}_timeseries.png")

    # 圖表 2：統計分布
    if seconds:
        plot_statistics(seconds, out_dir / f"{stem}_statistics.png")
        print_statistics(seconds)
    else:
        print("[WARN] 沒有每秒記錄，跳過統計圖")

    print(f"完成！圖表儲存於：{out_dir.resolve()}")
    print(f"  1. {stem}_timeseries.png  （時間序列折線圖）")
    print(f"  2. {stem}_statistics.png  （統計分布圖）")


if __name__ == "__main__":
    main()
