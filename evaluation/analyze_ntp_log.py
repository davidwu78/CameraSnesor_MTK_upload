#!/usr/bin/env python3
"""
NTP Log Analyzer
=================
分析 collect_ntp_log.py 產生的 JSONL 日誌，計算 NTP 同步品質指標，
並產生 WiFi vs 乙太網路的比較圖表。

指標說明：
  - System offset    : 系統時鐘與 NTP 伺服器的瞬時偏差（ms）
  - Last offset      : 上次同步時的偏差（ms）
  - RMS offset       : 均方根偏差，代表歷史穩定性（ms）
  - Root delay       : 到 NTP 源頭的網路延遲（ms）
  - Root dispersion  : 累積時間誤差上限（ms）
  - Update interval  : chrony 查詢 NTP 的間隔（秒），收斂後會變大
  - Max offset       : 整段時間的最大絕對偏差（ms）
  - Convergence time : 偏差首次低於閾值後保持穩定的時間點（秒）

Usage:
    # 分析單一日誌
    python3 evaluation/analyze_ntp_log.py --log ntp_logs/ntp_wifi.jsonl

    # 比較 WiFi 與乙太網路
    python3 evaluation/analyze_ntp_log.py \\
        --log ntp_logs/ntp_wifi.jsonl ntp_logs/ntp_ethernet.jsonl

    # 指定收斂閾值（預設 10ms）
    python3 evaluation/analyze_ntp_log.py --log *.jsonl --convergence-threshold 5
"""

import json
import argparse
import statistics
import sys
from pathlib import Path
from datetime import datetime, timezone


# ── 嘗試 import matplotlib（可選）────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[WARN] matplotlib 未安裝，將跳過圖表產生。可執行：pip3 install matplotlib", file=sys.stderr)


# ── 資料載入 ──────────────────────────────────────────────────────────────────

def load_log(path: Path) -> list[dict]:
    """載入 JSONL 日誌，回傳 record list。"""
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[WARN] {path}:{lineno} 解析失敗：{e}", file=sys.stderr)
    return records


def _ts_to_sec(records: list[dict]) -> dict:
    """將每筆 record 的 timestamp_utc 轉成相對於第一筆的秒數，回傳 {record: elapsed_sec} 對映。"""
    times = []
    for r in records:
        ts = r.get("timestamp_utc")
        if ts:
            try:
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                times.append((r, dt))
            except ValueError:
                pass
    if not times:
        return {}
    t0 = times[0][1]
    return {id(r): (dt - t0).total_seconds() for r, dt in times}


def extract_series(records: list[dict], key: str, scale: float = 1.0) -> tuple[list, list]:
    """從 records 中取出 (相對秒數, key * scale) 時間序列，過濾握缺失値。"""
    elapsed_map = _ts_to_sec(records)
    xs, ys = [], []
    for r in records:
        elapsed = elapsed_map.get(id(r))
        if elapsed is None:
            continue
        if key in r and r[key] is not None:
            xs.append(elapsed)
            ys.append(r[key] * scale)
    return xs, ys


# ── 統計計算 ──────────────────────────────────────────────────────────────────

def compute_stats(records: list[dict], convergence_threshold_ms: float = 10.0) -> dict:
    """計算一組 records 的統計摘要。"""
    sys_offsets_ms = [
        r["system_time_sec"] * 1000
        for r in records
        if "system_time_sec" in r
    ]
    last_offsets_ms = [
        r["last_offset_sec"] * 1000
        for r in records
        if "last_offset_sec" in r
    ]
    rms_offsets_ms = [
        r["rms_offset_sec"] * 1000
        for r in records
        if "rms_offset_sec" in r
    ]
    root_delays_ms = [
        r["root_delay_sec"] * 1000
        for r in records
        if "root_delay_sec" in r
    ]
    root_dispersions_ms = [
        r["root_dispersion_sec"] * 1000
        for r in records
        if "root_dispersion_sec" in r
    ]
    update_intervals = [
        r["update_interval_sec"]
        for r in records
        if "update_interval_sec" in r
    ]

    def safe_stats(data):
        if not data:
            return {"mean": None, "std": None, "min": None, "max": None, "median": None}
        return {
            "mean":   statistics.mean(data),
            "std":    statistics.stdev(data) if len(data) > 1 else 0.0,
            "min":    min(data),
            "max":    max(data),
            "median": statistics.median(data),
        }

    # 收斂時間：sys_offset 絕對値首次並「之後穩定」低於閾値的 elapsed_sec
    elapsed_map = _ts_to_sec(records)
    convergence_sec = None
    window = 5  # 至少連續 5 個取樣點在閾値內才算收斂
    abs_offsets = []
    for r in records:
        elapsed = elapsed_map.get(id(r))
        if elapsed is not None and "system_time_sec" in r:
            abs_offsets.append((elapsed, abs(r["system_time_sec"]) * 1000))

    for i in range(len(abs_offsets) - window + 1):
        chunk = abs_offsets[i:i + window]
        if all(v <= convergence_threshold_ms for _, v in chunk):
            convergence_sec = chunk[0][0]
            break

    # 利用 timestamp_utc 計算整體時長
    duration_sec = 0.0
    if records:
        t_vals = list(elapsed_map.values())
        duration_sec = max(t_vals) if t_vals else 0.0

    return {
        "n_samples":          len(records),
        "duration_sec":       duration_sec,
        "network":            records[0].get("network", "unknown") if records else "unknown",
        "convergence_sec":    convergence_sec,
        "convergence_threshold_ms": convergence_threshold_ms,
        "sys_offset_ms":      safe_stats(sys_offsets_ms),
        "last_offset_ms":     safe_stats(last_offsets_ms),
        "rms_offset_ms":      safe_stats(rms_offsets_ms),
        "root_delay_ms":      safe_stats(root_delays_ms),
        "root_dispersion_ms": safe_stats(root_dispersions_ms),
        "update_interval_s":  safe_stats(update_intervals),
    }


# ── 報告輸出 ──────────────────────────────────────────────────────────────────

def print_stats(stats: dict):
    """印出格式化統計摘要。"""
    net = stats["network"].upper()
    print(f"\n{'='*60}")
    print(f"  網路類型：{net}   取樣數：{stats['n_samples']}   時長：{stats['duration_sec']:.1f}s")
    print(f"{'='*60}")

    def fmt(s):
        if s["mean"] is None:
            return "  (no data)"
        return (
            f"  mean={s['mean']:+8.3f}  std={s['std']:7.3f}  "
            f"min={s['min']:+8.3f}  max={s['max']:+8.3f}  median={s['median']:+8.3f}"
        )

    print(f"  System offset (ms)     :{fmt(stats['sys_offset_ms'])}")
    print(f"  Last offset   (ms)     :{fmt(stats['last_offset_ms'])}")
    print(f"  RMS offset    (ms)     :{fmt(stats['rms_offset_ms'])}")
    print(f"  Root delay    (ms)     :{fmt(stats['root_delay_ms'])}")
    print(f"  Root dispersion (ms)   :{fmt(stats['root_dispersion_ms'])}")
    print(f"  Update interval (s)    :{fmt(stats['update_interval_s'])}")

    thr = stats["convergence_threshold_ms"]
    conv = stats["convergence_sec"]
    if conv is not None:
        print(f"\n  ✅ 收斂時間（|offset| < {thr}ms）: {conv:.1f}s ({conv/60:.1f} 分鐘後)")
    else:
        print(f"\n  ⚠️  未在觀測期間內收斂（閾值 {thr}ms）")
    print()


def print_comparison(stats_list: list[dict]):
    """印出多組網路的比較摘要表。"""
    print(f"\n{'='*70}")
    print(f"  WiFi vs 乙太網路 比較摘要")
    print(f"{'='*70}")
    print(f"{'指標':<28}", end="")
    for s in stats_list:
        print(f"  {s['network'].upper():>14}", end="")
    print()
    print("-" * 70)

    metrics = [
        ("Mean sys offset (ms)",    "sys_offset_ms",      "mean"),
        ("Max  sys offset (ms)",     "sys_offset_ms",      "max"),
        ("Std  sys offset (ms)",     "sys_offset_ms",      "std"),
        ("Mean RMS offset (ms)",     "rms_offset_ms",      "mean"),
        ("Final RMS offset (ms)",    "rms_offset_ms",      "min"),
        ("Mean root delay (ms)",     "root_delay_ms",      "mean"),
        ("Mean root dispersion(ms)", "root_dispersion_ms", "mean"),
        ("Max update interval (s)",  "update_interval_s",  "max"),
    ]

    for label, key, subkey in metrics:
        print(f"  {label:<26}", end="")
        for s in stats_list:
            val = s.get(key, {}).get(subkey)
            if val is not None:
                print(f"  {val:>14.3f}", end="")
            else:
                print(f"  {'N/A':>14}", end="")
        print()

    print("-" * 70)
    thr = stats_list[0]["convergence_threshold_ms"]
    print(f"  收斂時間（<{thr}ms）{'':<10}", end="")
    for s in stats_list:
        conv = s["convergence_sec"]
        val_str = f"{conv:.1f}s" if conv is not None else "未收斂"
        print(f"  {val_str:>14}", end="")
    print()
    print()


# ── 圖表產生 ──────────────────────────────────────────────────────────────────

COLORS = {
    "wifi":     "#FF6B6B",
    "ethernet": "#4ECDC4",
}
ALPHA = 0.85
LINE_W = 1.5


def plot_comparison(all_records: list[list[dict]], all_stats: list[dict],
                    out_dir: Path, convergence_threshold_ms: float):
    """產生比較圖表並存成 PNG。"""
    if not HAS_MATPLOTLIB:
        return None

    fig = plt.figure(figsize=(16, 14), facecolor="#1A1A2E")
    fig.suptitle(
        "NTP Synchronization Quality: WiFi vs Ethernet",
        fontsize=18, fontweight="bold", color="white", y=0.98
    )

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35,
                           top=0.93, bottom=0.07, left=0.08, right=0.97)

    ax_sys   = fig.add_subplot(gs[0, :])   # System offset（全寬）
    ax_rms   = fig.add_subplot(gs[1, 0])
    ax_delay = fig.add_subplot(gs[1, 1])
    ax_upd   = fig.add_subplot(gs[2, 0])
    ax_disp  = fig.add_subplot(gs[2, 1])

    axes = [ax_sys, ax_rms, ax_delay, ax_upd, ax_disp]
    for ax in axes:
        ax.set_facecolor("#0F0F23")
        ax.tick_params(colors="#CCCCCC", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.grid(True, color="#222244", linewidth=0.8, linestyle="--", alpha=0.6)
        ax.xaxis.label.set_color("#AAAACC")
        ax.yaxis.label.set_color("#AAAACC")
        ax.title.set_color("#DDDDFF")

    # ── 圖1：System offset ───────────────────────────────────────────────
    for records, stats in zip(all_records, all_stats):
        net = stats["network"]
        color = COLORS.get(net, "#FFFFFF")
        xs, ys = extract_series(records, "system_time_sec", scale=1000)
        ax_sys.plot([x / 60 for x in xs], ys,
                    color=color, linewidth=LINE_W, alpha=ALPHA, label=net.upper())
        # 標示收斂時間
        conv = stats["convergence_sec"]
        if conv is not None:
            ax_sys.axvline(conv / 60, color=color, linestyle=":", linewidth=1.2, alpha=0.7)
            ax_sys.text(conv / 60 + 0.05, max(ys) * 0.85 if ys else 0,
                        f"{net}: conv@{conv:.0f}s", color=color, fontsize=8, alpha=0.9)

    ax_sys.axhline(convergence_threshold_ms, color="#FFD700", linewidth=1,
                   linestyle="--", alpha=0.6, label=f"+{convergence_threshold_ms}ms threshold")
    ax_sys.axhline(-convergence_threshold_ms, color="#FFD700", linewidth=1,
                   linestyle="--", alpha=0.6)
    ax_sys.axhline(0, color="#FFFFFF", linewidth=0.6, alpha=0.4)
    ax_sys.set_title("System Time Offset vs NTP", fontsize=12, fontweight="bold")
    ax_sys.set_xlabel("Elapsed time (minutes)")
    ax_sys.set_ylabel("Offset (ms)")
    ax_sys.legend(facecolor="#1A1A2E", edgecolor="#333355", labelcolor="white", fontsize=10)

    # ── 圖2：RMS offset ──────────────────────────────────────────────────
    for records, stats in zip(all_records, all_stats):
        net = stats["network"]
        color = COLORS.get(net, "#FFFFFF")
        xs, ys = extract_series(records, "rms_offset_sec", scale=1000)
        ax_rms.plot([x / 60 for x in xs], ys,
                    color=color, linewidth=LINE_W, alpha=ALPHA, label=net.upper())
    ax_rms.set_title("RMS Offset", fontsize=11, fontweight="bold")
    ax_rms.set_xlabel("Elapsed time (minutes)")
    ax_rms.set_ylabel("RMS offset (ms)")
    ax_rms.legend(facecolor="#1A1A2E", edgecolor="#333355", labelcolor="white", fontsize=9)

    # ── 圖3：Root delay ──────────────────────────────────────────────────
    for records, stats in zip(all_records, all_stats):
        net = stats["network"]
        color = COLORS.get(net, "#FFFFFF")
        xs, ys = extract_series(records, "root_delay_sec", scale=1000)
        ax_delay.plot([x / 60 for x in xs], ys,
                      color=color, linewidth=LINE_W, alpha=ALPHA, label=net.upper())
    ax_delay.set_title("Root Delay (Network Latency to NTP)", fontsize=11, fontweight="bold")
    ax_delay.set_xlabel("Elapsed time (minutes)")
    ax_delay.set_ylabel("Root delay (ms)")
    ax_delay.legend(facecolor="#1A1A2E", edgecolor="#333355", labelcolor="white", fontsize=9)

    # ── 圖4：Update interval ─────────────────────────────────────────────
    for records, stats in zip(all_records, all_stats):
        net = stats["network"]
        color = COLORS.get(net, "#FFFFFF")
        xs, ys = extract_series(records, "update_interval_sec")
        ax_upd.step([x / 60 for x in xs], ys,
                    color=color, linewidth=LINE_W, alpha=ALPHA, label=net.upper(), where="post")
    ax_upd.set_title("Update Interval (↑ = More Stable)", fontsize=11, fontweight="bold")
    ax_upd.set_xlabel("Elapsed time (minutes)")
    ax_upd.set_ylabel("Interval (s)")
    ax_upd.legend(facecolor="#1A1A2E", edgecolor="#333355", labelcolor="white", fontsize=9)

    # ── 圖5：Root dispersion ─────────────────────────────────────────────
    for records, stats in zip(all_records, all_stats):
        net = stats["network"]
        color = COLORS.get(net, "#FFFFFF")
        xs, ys = extract_series(records, "root_dispersion_sec", scale=1000)
        ax_disp.plot([x / 60 for x in xs], ys,
                     color=color, linewidth=LINE_W, alpha=ALPHA, label=net.upper())
    ax_disp.set_title("Root Dispersion", fontsize=11, fontweight="bold")
    ax_disp.set_xlabel("Elapsed time (minutes)")
    ax_disp.set_ylabel("Dispersion (ms)")
    ax_disp.legend(facecolor="#1A1A2E", edgecolor="#333355", labelcolor="white", fontsize=9)

    # 儲存
    out_path = out_dir / "ntp_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[INFO] 圖表已儲存：{out_path.resolve()}")
    return out_path


def plot_single(records: list[dict], stats: dict,
                out_dir: Path, convergence_threshold_ms: float):
    """單一網路的詳細圖表。"""
    if not HAS_MATPLOTLIB:
        return None

    net = stats["network"]
    color = COLORS.get(net, "#66AAFF")

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), facecolor="#1A1A2E")
    fig.suptitle(f"NTP Sync Analysis — {net.upper()} ({stats['n_samples']} samples)",
                 fontsize=16, fontweight="bold", color="white", y=0.99)

    for ax in axes.flat:
        ax.set_facecolor("#0F0F23")
        ax.tick_params(colors="#CCCCCC", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.grid(True, color="#222244", linewidth=0.8, linestyle="--", alpha=0.6)
        ax.xaxis.label.set_color("#AAAACC")
        ax.yaxis.label.set_color("#AAAACC")
        ax.title.set_color("#DDDDFF")

    panels = [
        ("system_time_sec",     1000, "System Offset (ms)",       axes[0, 0]),
        ("last_offset_sec",     1000, "Last Offset (ms)",          axes[0, 1]),
        ("rms_offset_sec",      1000, "RMS Offset (ms)",           axes[1, 0]),
        ("root_delay_sec",      1000, "Root Delay (ms)",           axes[1, 1]),
        ("root_dispersion_sec", 1000, "Root Dispersion (ms)",      axes[2, 0]),
        ("update_interval_sec",    1, "Update Interval (s)",       axes[2, 1]),
    ]

    for key, scale, title, ax in panels:
        xs, ys = extract_series(records, key, scale)
        xs_min = [x / 60 for x in xs]
        if key == "update_interval_sec":
            ax.step(xs_min, ys, color=color, linewidth=LINE_W, alpha=ALPHA, where="post")
        else:
            ax.plot(xs_min, ys, color=color, linewidth=LINE_W, alpha=ALPHA)
            ax.axhline(0, color="#FFFFFF", linewidth=0.6, alpha=0.3)
            if "offset" in key.lower():
                ax.axhline(convergence_threshold_ms, color="#FFD700",
                           linewidth=1, linestyle="--", alpha=0.5)
                ax.axhline(-convergence_threshold_ms, color="#FFD700",
                           linewidth=1, linestyle="--", alpha=0.5)

        # 收斂線
        conv = stats.get("convergence_sec")
        if conv is not None and "offset" in key.lower():
            ax.axvline(conv / 60, color="#FF9900", linewidth=1.5,
                       linestyle=":", alpha=0.8, label=f"conv@{conv:.0f}s")
            ax.legend(facecolor="#1A1A2E", edgecolor="#333355",
                      labelcolor="#FF9900", fontsize=8)

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Elapsed time (minutes)")
        ax.set_ylabel(title)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = out_dir / f"ntp_{net}_detail.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[INFO] 圖表已儲存：{out_path.resolve()}")
    return out_path


# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="NTP Log Analyzer — 分析 collect_ntp_log.py 產生的 JSONL 日誌"
    )
    parser.add_argument(
        "--log", nargs="+", required=True, metavar="JSONL",
        help="一或多個 JSONL 日誌檔案路徑"
    )
    parser.add_argument(
        "--convergence-threshold", type=float, default=10.0, metavar="MS",
        help="收斂判定閾值，單位 ms（預設 10.0）"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="圖表輸出目錄（預設：與第一個日誌相同目錄）"
    )
    args = parser.parse_args()

    log_paths = [Path(p) for p in args.log]
    for p in log_paths:
        if not p.exists():
            print(f"[ERROR] 找不到檔案：{p}", file=sys.stderr)
            sys.exit(1)

    out_dir = Path(args.output_dir) if args.output_dir else log_paths[0].parent
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    all_stats   = []

    for path in log_paths:
        print(f"\n[INFO] 載入：{path}")
        records = load_log(path)
        if not records:
            print(f"[WARN] {path} 沒有有效資料，跳過", file=sys.stderr)
            continue
        stats = compute_stats(records, convergence_threshold_ms=args.convergence_threshold)
        print_stats(stats)
        all_records.append(records)
        all_stats.append(stats)

        # 單一詳細圖
        plot_single(records, stats, out_dir, args.convergence_threshold)

    # 多組比較
    if len(all_records) >= 2:
        print_comparison(all_stats)
        plot_comparison(all_records, all_stats, out_dir, args.convergence_threshold)

    if not HAS_MATPLOTLIB:
        print("\n[TIP] 安裝 matplotlib 可產生圖表：pip3 install matplotlib")


if __name__ == "__main__":
    main()
