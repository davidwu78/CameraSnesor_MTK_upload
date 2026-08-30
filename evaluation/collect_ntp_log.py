#!/usr/bin/env python3
"""
NTP Log Collector
==================
每隔固定秒數取樣 chronyc tracking，持續指定時間後輸出 JSONL 日誌。
用於比較 WiFi 與乙太網路下的 NTP 同步效果。

Usage:
    # WiFi 實驗（15 分鐘，每 5 秒取樣）
    python3 collect_ntp_log.py --network wifi --duration 900 --interval 5

    # 乙太網路實驗
    python3 collect_ntp_log.py --network ethernet --duration 900 --interval 5

    # 自訂輸出路徑
    python3 collect_ntp_log.py --network wifi --output ntp_logs/ntp_wifi.jsonl

Output:
    每行一個 JSON 物件，包含取樣時間與 chronyc tracking 所有欄位。
"""

import subprocess
import json
import time
import argparse
import re
import sys
from pathlib import Path
from datetime import datetime, timezone


# ── 解析 chronyc tracking 輸出 ─────────────────────────────────────────────

def parse_tracking(output: str) -> dict:
    """將 chronyc tracking 的文字輸出解析成 dict。"""
    result = {}

    patterns = {
        "reference_ip":       r"Reference ID\s*:\s*\S+\s+\(([^)]+)\)",
        "stratum":             r"Stratum\s*:\s*(\d+)",
        "system_time_sec":     r"System time\s*:\s*([\d.]+)\s+seconds\s+(fast|slow)",
        "last_offset_sec":     r"Last offset\s*:\s*([+-]?[\d.]+)\s+seconds",
        "rms_offset_sec":      r"RMS offset\s*:\s*([\d.]+)\s+seconds",
        "frequency_ppm":       r"Frequency\s*:\s*([\d.]+)\s+ppm\s+(slow|fast)",
        "residual_freq_ppm":   r"Residual freq\s*:\s*([+-]?[\d.]+)\s+ppm",
        "skew_ppm":            r"Skew\s*:\s*([\d.]+)\s+ppm",
        "root_delay_sec":      r"Root delay\s*:\s*([\d.]+)\s+seconds",
        "root_dispersion_sec": r"Root dispersion\s*:\s*([\d.]+)\s+seconds",
        "update_interval_sec": r"Update interval\s*:\s*([\d.]+)\s+seconds",
        "leap_status":         r"Leap status\s*:\s*(.+)",
    }

    for key, pat in patterns.items():
        m = re.search(pat, output)
        if m:
            result[key] = m.group(1).strip()

    # 把數值欄位轉成 float
    float_keys = [
        "last_offset_sec", "rms_offset_sec",
        "frequency_ppm", "residual_freq_ppm", "skew_ppm",
        "root_delay_sec", "root_dispersion_sec", "update_interval_sec",
    ]
    for k in float_keys:
        if k in result:
            try:
                result[k] = float(result[k])
            except ValueError:
                pass

    result["stratum"] = int(result.get("stratum", 0))

    # system_time：解析數值與方向
    m = re.search(r"System time\s*:\s*([\d.]+)\s+seconds\s+(fast|slow)", output)
    if m:
        val = float(m.group(1))
        sign = m.group(2)
        result["system_time_sec"] = val if sign == "fast" else -val

    # frequency：slow 為負（時鐘跑慢）
    m = re.search(r"Frequency\s*:\s*([\d.]+)\s+ppm\s+(slow|fast)", output)
    if m:
        val = float(m.group(1))
        sign = m.group(2)
        result["frequency_ppm"] = -val if sign == "slow" else val

    return result


def sample_once() -> dict | None:
    """執行 chronyc tracking 並回傳解析後的 dict；失敗回傳 None。"""
    try:
        proc = subprocess.run(
            ["chronyc", "tracking"],
            capture_output=True, text=True, timeout=10
        )
        if proc.returncode != 0:
            print(f"[WARN] chronyc returned {proc.returncode}: {proc.stderr.strip()}", file=sys.stderr)
            return None
        return parse_tracking(proc.stdout)
    except Exception as e:
        print(f"[WARN] chronyc error: {e}", file=sys.stderr)
        return None


# ── 主程式 ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="NTP Log Collector — 取樣 chronyc tracking 並存成 JSONL"
    )
    parser.add_argument(
        "--network", required=True, choices=["wifi", "ethernet"],
        help="網路類型標籤（wifi 或 ethernet）"
    )
    parser.add_argument(
        "--duration", type=int, default=86400,
        help="總取樣時間（秒），預設 900（15 分鐘）"
    )
    parser.add_argument(
        "--interval", type=float, default=30,
        help="取樣間隔（秒），預設 5"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="輸出檔案路徑（預設：ntp_logs/ntp_<network>_<timestamp>.jsonl）"
    )
    args = parser.parse_args()

    # 決定輸出路徑
    if args.output:
        out_path = Path(args.output)
    else:
        log_dir = Path(__file__).parent / "ntp_logs"
        log_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = log_dir / f"ntp_{args.network}_{ts}.jsonl"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_samples = int(args.duration / args.interval)
    print(f"[INFO] 網路類型   : {args.network}")
    print(f"[INFO] 取樣時間   : {args.duration} 秒（{args.duration/60:.1f} 分鐘）")
    print(f"[INFO] 取樣間隔   : {args.interval} 秒")
    print(f"[INFO] 預計取樣數 : {total_samples} 次")
    print(f"[INFO] 輸出檔案   : {out_path}")
    print(f"[INFO] 開始時間   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    start_time = time.monotonic()
    end_time = start_time + args.duration
    success_count = 0
    sample_count = 0

    with open(out_path, "w", encoding="utf-8") as f:
        while time.monotonic() < end_time:
            loop_start = time.monotonic()
            now_utc = datetime.now(timezone.utc)
            elapsed = loop_start - start_time

            data = sample_once()
            if data is not None:
                record = {
                    "timestamp_utc": now_utc.isoformat(),
                    "network":       args.network,
                    **data,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()
                success_count += 1

                # 進度顯示
                pct = elapsed / args.duration * 100
                sys_t_ms = data.get("system_time_sec", 0) * 1000
                rms_ms   = data.get("rms_offset_sec", 0) * 1000
                print(
                    f"[{elapsed:6.1f}s / {pct:5.1f}%] "
                    f"sys_offset={sys_t_ms:+8.3f}ms  "
                    f"rms={rms_ms:7.3f}ms  "
                    f"update_interval={data.get('update_interval_sec', 0):.1f}s"
                )
            else:
                print(f"[{elapsed:6.1f}s] 取樣失敗，跳過", file=sys.stderr)

            sample_count += 1

            # 精準等到下次取樣時間
            next_sample = loop_start + args.interval
            sleep_time = next_sample - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)

    print("=" * 60)
    print(f"[INFO] 完成！共取樣 {success_count}/{sample_count} 次")
    print(f"[INFO] 日誌已儲存至：{out_path.resolve()}")
    print(f"[INFO] 分析指令：")
    print(f"       python3 evaluation/analyze_ntp_log.py --log {out_path.resolve()}")


if __name__ == "__main__":
    main()
