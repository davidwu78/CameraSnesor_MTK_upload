#!/usr/bin/env python3
"""
trigger_inference.py — Sensing Layer Trigger Script
=====================================================
直接透過 MQTT RPC 呼叫 camera-agent，不需要啟動 App / Content Layer。
適用於 Evaluation 實驗：單機 trigger 相機初始化 + TrackNet 推論。

依賴：pip install paho-mqtt  (只需要這一個套件)

Usage:

    # 先啟動 docker
    docker compose up
    # 啟動推論（預設設定）
    python3 evaluation/trigger_inference.py --action start

    # 停止推論
    python3 evaluation/trigger_inference.py --action stop

    # 自訂 broker / 設備
    python3 evaluation/trigger_inference.py --action start \\
        --broker 140.113.216.120 --port 1885 \\
        --device tcam-39320299 \\
        --width 640 --height 480

    # 從容器內部執行（container 已掛載 /app）
    docker exec camerasensor_dev_env \
        micromamba run -n camerasensor \
        python3 /app/evaluation/trigger_inference.py --action start
"""

import argparse
import json
import time
import threading
import sys

import paho.mqtt.client as mqtt

# ── Default settings (from /home/ubuntu/camerasensor/config) ──────────────────
DEFAULT_BROKER  = "140.113.216.120"
DEFAULT_PORT    = 1885
DEFAULT_DEVICE  = "tcam-39320299"
DEFAULT_WIDTH   = 640
DEFAULT_HEIGHT  = 480
DEFAULT_FPS     = 120
RPC_TIMEOUT     = 15  # seconds


# ── Low-level RPC helper ───────────────────────────────────────────────────────

class SimpleRpcClient:
    """
    最簡單的同步 MQTT RPC 客戶端，對應 lib/Rpc.py 的 _call_rpc_sync。
    Payload 格式：{"args": [], "kwargs": {...}}
    """
    def __init__(self, broker, port, client_id="trigger_inference"):
        self.mqttc = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.mqttc.on_connect = self._on_connect
        self.mqttc.connect(broker, port, keepalive=60)
        self.mqttc.loop_start()
        time.sleep(0.5)  # wait for connection

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        status = "OK" if reason_code == 0 else f"FAILED (code={reason_code})"
        print(f"[MQTT] Connected to broker: {status}")

    def call(self, device, layer, func, timeout=RPC_TIMEOUT, **kwargs):
        """Send an RPC call and wait for the return value."""
        call_topic   = f"/CALL/{device}/{layer}/{func}"
        return_topic = f"/RETURN/{device}/{layer}/{func}"
        payload      = json.dumps({"args": [], "kwargs": kwargs})

        result = [None]
        lock   = threading.Event()

        def on_return(client, userdata, msg):
            try:
                result[0] = json.loads(msg.payload)
            except Exception:
                result[0] = msg.payload.decode()
            lock.set()

        self.mqttc.message_callback_add(return_topic, on_return)
        self.mqttc.subscribe(return_topic, qos=2)

        print(f"  → CALL  {call_topic}")
        self.mqttc.publish(call_topic, payload, qos=2)

        ok = lock.wait(timeout)
        self.mqttc.message_callback_remove(return_topic)
        self.mqttc.unsubscribe(return_topic)

        if not ok:
            raise TimeoutError(f"No response from {call_topic} within {timeout}s")

        print(f"  ← RETURN {json.dumps(result[0])[:120]}")
        return result[0]

    def disconnect(self):
        self.mqttc.loop_stop()
        self.mqttc.disconnect()


# ── Sequence helpers ───────────────────────────────────────────────────────────

def start_inference(rpc, device, width, height):
    print("\n[Step 1/4] Camera init ...")
    rpc.call(device, "CameraLayer", "init",
             software_trigger=False, resync=False)

    print("\n[Step 2/4] Camera start streaming ...")
    timestamp_ns = time.time_ns()
    rpc.call(device, "CameraLayer", "start",
             timestamp_ns=timestamp_ns)

    print("\n[Step 3/4] Start ImageBuffer (mode=none, no disk write) ...")
    rpc.call(device, "CameraLayer", "startRecording",
             image_buf=True,
             image_res=[width, height],
             save_dirname="",
             cam_idx=0,
             mode="none")

    print("\n[Step 4/4] Start TrackNet inference ...")
    ret = rpc.call(device, "SensingLayer", "TrackNet/start",
                   camera_origin_size=[width, height],
                   tracknet_ver="tracknet_1000",
                   weights_filename="best.tflite.mdla3.dla",
                   replay_dirname="eval_run",
                   cam_idx=0)

    if isinstance(ret, dict) and ret.get("status") == "ready":
        print("\n✅ TrackNet inference started successfully.")
    else:
        print(f"\n⚠ TrackNet returned: {ret}")


def stop_inference(rpc, device):
    print("\n[Step 1/2] Stop TrackNet ...")
    try:
        ret = rpc.call(device, "SensingLayer", "TrackNet/stop", timeout=30)
        print(f"  Status: {ret}")
    except TimeoutError:
        print("  ⚠ TrackNet/stop timed out (model may still be processing last batch)")

    print("\n[Step 2/2] Release camera ...")
    try:
        rpc.call(device, "CameraLayer", "release")
        print("\n✅ Camera released.")
    except TimeoutError:
        print("  ⚠ Release timed out.")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Trigger camera-agent inference via MQTT RPC (no app layer needed)"
    )
    parser.add_argument("--action",  required=True, choices=["start", "stop"],
                        help="'start' to begin inference, 'stop' to end it")
    parser.add_argument("--broker",  default=DEFAULT_BROKER,
                        help=f"MQTT broker IP (default: {DEFAULT_BROKER})")
    parser.add_argument("--port",    default=DEFAULT_PORT, type=int,
                        help=f"MQTT broker port (default: {DEFAULT_PORT})")
    parser.add_argument("--device",  default=DEFAULT_DEVICE,
                        help=f"camera-agent device name (default: {DEFAULT_DEVICE})")
    parser.add_argument("--width",   default=DEFAULT_WIDTH, type=int,
                        help=f"camera width (default: {DEFAULT_WIDTH})")
    parser.add_argument("--height",  default=DEFAULT_HEIGHT, type=int,
                        help=f"camera height (default: {DEFAULT_HEIGHT})")
    args = parser.parse_args()

    print(f"[Config] broker={args.broker}:{args.port}  device={args.device}  "
          f"resolution={args.width}x{args.height}")

    try:
        rpc = SimpleRpcClient(args.broker, args.port)
    except Exception as e:
        print(f"[Error] Cannot connect to MQTT broker: {e}")
        sys.exit(1)

    try:
        if args.action == "start":
            start_inference(rpc, args.device, args.width, args.height)
        else:
            stop_inference(rpc, args.device)
    except TimeoutError as e:
        print(f"\n[Timeout] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[Error] {e}")
        sys.exit(1)
    finally:
        rpc.disconnect()


if __name__ == "__main__":
    main()
