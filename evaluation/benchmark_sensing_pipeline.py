#!/usr/bin/env python3
"""
benchmark_sensing_pipeline.py
==============================
以 Dummy Input 完整模擬 ImageBufferPredictor_v2 的三階段 Pipeline，
不依賴相機硬體、MQTT、ImageBuffer，可在容器內獨立執行。

量測目標（Sensing Layer）：
  [Preprocess] → [DLA Inference] → [Postprocess]

Camera Layer 的 120fps 速率限制被移除，Pipeline 全速運行，
可得到各階段的真實瓶頸延遲。

Usage（在容器內執行）:
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_sensing_pipeline.py

    # 自訂參數
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_sensing_pipeline.py \\
        --model /app/LayerSensing/TrackNet/Tracknet1000/weights/best.tflite.mdla3.dla \\
        --duration 30 \\
        --nb-threads 2 \\
        --csv /app/evaluation/results/sensing_benchmark.csv
"""

import sys
import os
import time
import queue
import threading
import argparse
import csv
import statistics
import warnings
from pathlib import Path

import numpy as np
import cv2

# ── Suppress Numba warnings ────────────────────────────────────────────────────
try:
    from numba.core.errors import NumbaWarning
    warnings.simplefilter('ignore', category=NumbaWarning)
    from numba import njit, prange
    NUMBA_OK = True
except ImportError:
    NUMBA_OK = False
    print("[WARN] Numba not found, using numpy fallback for median.")

# ── NeuronInference SDK ────────────────────────────────────────────────────────
# 支援從容器內 /app 或 /NeuronModule 路徑載入
_neuron_loaded = False
for _search in [
    "/app",
    "/NeuronModule",
    str(Path(__file__).resolve().parents[1]),   # camerasensor root
]:
    if _search not in sys.path:
        sys.path.insert(0, _search)
try:
    from NeuronModule.neuron_sdk_wrapper_v2 import NeuronInference
    _neuron_loaded = True
except ImportError:
    try:
        from neuron_sdk_wrapper_v2 import NeuronInference
        _neuron_loaded = True
    except ImportError:
        print("[ERROR] Cannot import NeuronInference. Run inside the container.")
        sys.exit(1)

# ── Default settings ───────────────────────────────────────────────────────────
DEFAULT_MODEL    = "/app/LayerSensing/TrackNet/Tracknet1000/weights/best_core1_relax_opt3.dla"
DEFAULT_DURATION = 120       # seconds to run after warmup
WARMUP_SECS      = 10        # discard first N seconds
TRACK_SIZE       = 10       # frames per batch (same as ImageBufferPredictor_v2)
IMGSZ            = 640      # model input size
FRAME_H, FRAME_W = 480, 640 # dummy camera resolution (BGR, same as real camera output)
NB_THREADS       = 2
BACKLOG          = 2048


# ── Numba fast median (CPU fallback) ─────────────────────────────────────────
if NUMBA_OK:
    @njit(fastmath=True, nogil=True, parallel=True)
    def fast_median_10(img_concat):
        h, w = img_concat.shape[1], img_concat.shape[2]
        out = np.empty((h, w), dtype=np.uint8)
        for y in prange(h):
            for x in range(w):
                arr = np.empty(10, dtype=np.uint8)
                for i in range(10):
                    arr[i] = img_concat[i, y, x]
                for i in range(1, 10):
                    key = arr[i]
                    j = i - 1
                    while j >= 0 and arr[j] > key:
                        arr[j + 1] = arr[j]
                        j -= 1
                    arr[j + 1] = key
                out[y, x] = arr[5]
        return out
else:
    def fast_median_10(img_concat):
        return np.median(img_concat, axis=0).astype(np.uint8)


# ── pyopencl combined Median+Math kernel (Branchless Sort) ─────────────────
# Optimisations vs original:
#   [M2] Branchless Sorting Network: 29 fixed comparators (Batcher OEMergesort)
#        replaces insertion sort, eliminates GPU SIMD branch-divergence stalls.
#   NOTE: M1 Zero-Copy for input was reverted. Writing to a mapped buffer without
#         enqueue_unmap_mem_object before kernel dispatch causes Mali cache coherency
#         issues (GPU reads stale data), leading to accuracy degradation.
#         Input uses enqueue_copy (coherency-safe). Output uses mapped read buffer.
# Net data moved per batch: 4 MB uint8 (in, copy) + 16 MB float32 (out, mapped).
_OCL_SRC = r"""
/* Branchless swap macro — compiled to native min/max vector instructions */
#define MINMAX(a,b) { uchar _lo = min((a),(b)); uchar _hi = max((a),(b)); (a)=_lo; (b)=_hi; }

__kernel void preprocess10(
    __global const uchar* frames,  /* (N*H*W) uint8,   frame-major, zero-copy mapped */
    __global       float* output,  /* (N*H*W) float32, zero-copy mapped               */
    const int N, const int H, const int W
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;
    int pixel  = y * W + x;
    int stride = H * W;

    /* Load 10 pixels */
    uchar orig0 = frames[0*stride+pixel]; uchar orig1 = frames[1*stride+pixel];
    uchar orig2 = frames[2*stride+pixel]; uchar orig3 = frames[3*stride+pixel];
    uchar orig4 = frames[4*stride+pixel]; uchar orig5 = frames[5*stride+pixel];
    uchar orig6 = frames[6*stride+pixel]; uchar orig7 = frames[7*stride+pixel];
    uchar orig8 = frames[8*stride+pixel]; uchar orig9 = frames[9*stride+pixel];

    uchar a0=orig0,a1=orig1,a2=orig2,a3=orig3,a4=orig4;
    uchar a5=orig5,a6=orig6,a7=orig7,a8=orig8,a9=orig9;

    /* Batcher's Odd-Even Mergesort — 29 comparators, fully unrolled, no branches */
    MINMAX(a0,a5); MINMAX(a1,a6); MINMAX(a2,a7); MINMAX(a3,a8); MINMAX(a4,a9);
    MINMAX(a0,a3); MINMAX(a1,a4); MINMAX(a5,a8); MINMAX(a6,a9);
    MINMAX(a0,a2); MINMAX(a3,a6); MINMAX(a7,a9);
    MINMAX(a0,a1); MINMAX(a2,a4); MINMAX(a5,a7); MINMAX(a8,a9);
    MINMAX(a1,a2); MINMAX(a3,a5); MINMAX(a4,a6); MINMAX(a7,a8);
    MINMAX(a1,a3); MINMAX(a2,a5); MINMAX(a4,a7); MINMAX(a6,a8);
    MINMAX(a2,a3); MINMAX(a5,a6);
    MINMAX(a3,a4); MINMAX(a5,a6); MINMAX(a4,a5);
    /* a5 = upper-median of 10 elements */
    uchar med = a5;

    /* Saturated subtract + normalize — write float32 to zero-copy output buffer */
    float inv255 = 1.0f / 255.0f;
    output[0*stride+pixel] = (float)(orig0>med ? orig0-med : 0) * inv255;
    output[1*stride+pixel] = (float)(orig1>med ? orig1-med : 0) * inv255;
    output[2*stride+pixel] = (float)(orig2>med ? orig2-med : 0) * inv255;
    output[3*stride+pixel] = (float)(orig3>med ? orig3-med : 0) * inv255;
    output[4*stride+pixel] = (float)(orig4>med ? orig4-med : 0) * inv255;
    output[5*stride+pixel] = (float)(orig5>med ? orig5-med : 0) * inv255;
    output[6*stride+pixel] = (float)(orig6>med ? orig6-med : 0) * inv255;
    output[7*stride+pixel] = (float)(orig7>med ? orig7-med : 0) * inv255;
    output[8*stride+pixel] = (float)(orig8>med ? orig8-med : 0) * inv255;
    output[9*stride+pixel] = (float)(orig9>med ? orig9-med : 0) * inv255;
}
"""

try:
    import pyopencl as _cl
    _PYOCL = True
except ImportError:
    _PYOCL = False
    print("[OCL] pyopencl not found — using Numba median fallback.")
    print("[OCL]   Install: pip install pyopencl")


# ── Non-max suppression (identical to ImageBufferPredictor_v2) ────────────────
def non_max_suppression(pred_conf, pred_x, pred_y,
                         conf_threshold=0.5, dis_tolerance=10, stride=8):
    mask = pred_conf >= conf_threshold
    y_coords, x_coords = np.where(mask)
    if len(y_coords) == 0:
        return []
    conf_values = pred_conf[y_coords, x_coords]
    sorted_indices = np.argsort(-conf_values)
    sorted_conf_values = conf_values[sorted_indices]
    sorted_y = y_coords[sorted_indices]
    sorted_x = x_coords[sorted_indices]
    keep, result = [], []
    center = stride / 2.0
    px_0 = pred_x[sorted_y, sorted_x, 0]
    px_1 = pred_x[sorted_y, sorted_x, 1]
    py_0 = pred_y[sorted_y, sorted_x, 0]
    py_1 = pred_y[sorted_y, sorted_x, 1]
    xs1 = center * stride - px_0 + px_1
    ys1 = center * stride - py_0 + py_1
    current_xs = sorted_x * stride + xs1
    current_ys = sorted_y * stride + ys1
    for i in range(len(sorted_conf_values)):
        cx, cy, conf = current_xs[i], current_ys[i], sorted_conf_values[i].item()
        is_far_enough = True
        if keep:
            keep_arr = np.array(keep)
            dists_sq = (keep_arr[:, 0] - cx)**2 + (keep_arr[:, 1] - cy)**2
            if np.any(dists_sq < dis_tolerance**2):
                is_far_enough = False
        if is_far_enough:
            keep.append((cx, cy, conf))
            result.append((sorted_x[i], sorted_y[i], conf))
    return result


# ── Benchmark class ────────────────────────────────────────────────────────────

class SensingPipelineBenchmark:
    """
    完整模擬 ImageBufferPredictor_v2 的三階段 Pipeline，
    使用 Dummy Input 取代相機輸入，Pipeline 全速運行。
    """

    def __init__(self, model_path: str, nb_threads: int = NB_THREADS,
                 backlog: int = BACKLOG, duration: int = DEFAULT_DURATION,
                 csv_path: str = None, preprocess_mode: str = 'gpu'):
        self.model_path  = model_path
        self.nb_threads  = nb_threads
        self.backlog     = backlog
        self.duration    = duration
        self.csv_path    = csv_path
        self.preprocess_mode = preprocess_mode

        self.track_size = TRACK_SIZE
        self.imgsz      = IMGSZ

        cv2.ocl.setUseOpenCL(True)
        print(f"[Config] OpenCV OpenCL: {cv2.ocl.useOpenCL()}")
        print(f"[Config] Model: {model_path}")
        print(f"[Config] DLA threads: {nb_threads}, backlog: {backlog}")
        print(f"[Config] Duration: {duration}s (+ {WARMUP_SECS}s warmup)")
        print(f"[Config] Preprocess mode: {preprocess_mode}")

        # Initialise pyopencl combined Median+Math kernel
        self._ocl_ok = False
        if preprocess_mode == 'gpu' and _PYOCL:
            self._init_ocl()

        print("[Init] Loading Neuron Model ...")
        try:
            self.model = NeuronInference(model_path, nbThreads=nb_threads, backlog=backlog)
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            sys.exit(1)
        print("[Init] Model loaded.")

        self.infer_q  = queue.Queue(maxsize=512)
        self.result_q = queue.Queue(maxsize=512)
        self.running  = False

        self.infer_start_times = {}  # Track enqueue timestamps for actual DLA latency
        self.perf_lock = threading.Lock()
        self._reset_metrics()

        # Per-window records (written to CSV)
        self.records = []

    def _reset_metrics(self):
        self.perf_metrics = {
            'pre_count': 0,
            'pre_pad': 0.0, 'pre_stack': 0.0, 'pre_median': 0.0, 'pre_math': 0.0,
            'inf_results_count': 0,
            'inf_time_total': 0.0,  # Actual cumulative DLA inference time
            'post_count': 0, 'post_time': 0.0,
        }

    # ── Dummy frame generator (replaces ImageBuffer) ──────────────────────────

    def _generate_dummy_frame(self) -> np.ndarray:
        """生成一張灰階 dummy frame (480×640)，模擬 C++ GStreamer GRAY8 輸出。"""
        return np.random.randint(0, 255, (FRAME_H, FRAME_W), dtype=np.uint8)

    # ── OCL kernel init ───────────────────────────────────────────────────────

    def _init_ocl(self):
        """Compile preprocess10 kernel; allocate Zero-Copy host-mapped buffers."""
        try:
            platforms = _cl.get_platforms()
            device = None
            for p in platforms:
                devs = p.get_devices(device_type=_cl.device_type.GPU)
                if devs:
                    device = devs[0]
                    break
            if device is None:
                print("[OCL] No GPU device found — Numba fallback.")
                return
            self._ocl_ctx   = _cl.Context([device])
            self._ocl_queue = _cl.CommandQueue(self._ocl_ctx)
            prog = _cl.Program(self._ocl_ctx, _OCL_SRC).build()
            self._ocl_k = prog.preprocess10

            mf = _cl.mem_flags
            n_in  = TRACK_SIZE * IMGSZ * IMGSZ          # uint8 bytes  (4 MB)
            n_out = TRACK_SIZE * IMGSZ * IMGSZ * 4      # float32 bytes (16 MB)
            # Input: standard device buffer + pre-allocated staging array
            self._ocl_in_buf   = _cl.Buffer(self._ocl_ctx,
                                             mf.READ_ONLY,
                                             size=n_in)
            # Pre-allocated contiguous staging buffer (avoids per-call np.stack)
            self._ocl_in_stage = np.empty((TRACK_SIZE, IMGSZ, IMGSZ), dtype=np.uint8)
            # Output: ALLOC_HOST_PTR + mapped once (GPU writes, CPU reads safely)
            self._ocl_out_buf  = _cl.Buffer(self._ocl_ctx,
                                             mf.WRITE_ONLY | mf.ALLOC_HOST_PTR,
                                             size=n_out)
            self._ocl_out_map, _ev = _cl.enqueue_map_buffer(
                self._ocl_queue, self._ocl_out_buf,
                _cl.map_flags.READ,
                0, (TRACK_SIZE, IMGSZ, IMGSZ), np.float32,
                is_blocking=True)

            # Warmup: trigger JIT compilation on first real dispatch
            _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)
            self._ocl_k(self._ocl_queue, (IMGSZ, IMGSZ), None,
                        self._ocl_in_buf, self._ocl_out_buf,
                        np.int32(TRACK_SIZE), np.int32(IMGSZ), np.int32(IMGSZ))
            self._ocl_queue.finish()
            self._ocl_ok = True
            print(f"[OCL] preprocess10 kernel ready on: {device.name}")
            print(f"[OCL] M2 Branchless Sort active; "
                  f"input enqueue_copy ({n_in//1024//1024}MB), "
                  f"output mapped ({n_out//1024//1024}MB float32)")
        except Exception as e:
            print(f"[OCL] Init failed ({e}) — Numba fallback.")

    # ── OCL combined Median+Math ──────────────────────────────────────────────

    def _ocl_preprocess10(self, frames: list) -> np.ndarray:
        """[M2] GPU dispatch: branchless sort→median→subtract→/255.

        Input:  frames written into pre-allocated staging numpy array,
                then pushed to GPU via enqueue_copy (coherency guaranteed).
        Output: GPU writes float32 to ALLOC_HOST_PTR mapped buffer;
                CPU reads directly from mapped pointer after finish().

        Returns contiguous float32 array, shape (1, 10, IMGSZ, IMGSZ).
        """
        # Write frames into pre-allocated staging buffer (no per-call np.stack)
        for i, f in enumerate(frames):
            self._ocl_in_stage[i] = f

        # enqueue_copy guarantees GPU sees the updated data (cache-coherent)
        _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)

        # Single kernel dispatch (M2 branchless sort + median + math)
        self._ocl_k(self._ocl_queue, (IMGSZ, IMGSZ), None,
                    self._ocl_in_buf, self._ocl_out_buf,
                    np.int32(TRACK_SIZE), np.int32(IMGSZ), np.int32(IMGSZ))
        self._ocl_queue.finish()

        # Read from mapped output buffer (GPU-written, CPU-readable, no extra copy)
        return self._ocl_out_map[np.newaxis].copy()  # (1,10,H,W) float32

    # ── Preprocess ────────────────────────────────────────────────────────────
    # Pad/Resize : CPU numpy  (~2.8ms)
    # Median+Math: OCL single kernel if pyopencl available, else Numba+numpy

    def _preprocess(self):
        frames = []
        t_pad_total = 0.0

        for _ in range(self.track_size):
            img = self._generate_dummy_frame()
            t_pad_s = time.time()
            # frame.image 已是單通道灰階（C++ capsfilter GRAY8），無需 cvtColor
            h, w = img.shape[:2]
            sq = max(h, w)
            padded = np.zeros((sq, sq), dtype=np.uint8)
            padded[:h, :w] = img
            frames.append(cv2.resize(padded, (self.imgsz, self.imgsz),
                                     interpolation=cv2.INTER_LINEAR))
            t_pad_total += time.time() - t_pad_s

        t_stack_s = time.time()
        img_concat = np.stack(frames, axis=0)
        t_stack = time.time() - t_stack_s

        if self._ocl_ok:
            # ── GPU path: Median + Math in one kernel dispatch ──────────────
            t_median_s = time.time()
            input_data = self._ocl_preprocess10(frames)
            t_median = time.time() - t_median_s
            t_math = 0.0  # absorbed into GPU kernel
        else:
            # ── CPU path: Numba median + numpy math ────────────────────────
            t_median_s = time.time()
            median_val = fast_median_10(img_concat)
            t_median = time.time() - t_median_s

            t_math_s = time.time()
            input_data = np.empty(
                (1, self.track_size, self.imgsz, self.imgsz), dtype=np.float32)
            for i in range(self.track_size):
                diff = cv2.subtract(frames[i], median_val)
                np.multiply(diff, 1.0/255.0, out=input_data[0, i], dtype=np.float32)
            input_data = np.ascontiguousarray(input_data)
            t_math = time.time() - t_math_s

        return input_data, {
            'pad': t_pad_total, 'stack': t_stack,
            'median': t_median, 'math': t_math,
        }

    # ── Postprocess (identical logic to ImageBufferPredictor_v2._postprocess) ─

    def _postprocess(self, output_np: np.ndarray):
        conf_threshold = 0.5
        feat_no, cell_num, stride = 8, 80, 8
        feats = output_np.reshape(9, 64000)
        pred_distri = feats[:feat_no, :]
        pred_probs  = feats[feat_no:, :]
        pred_probs  = pred_probs.T
        pred_pos    = pred_distri.T
        each_probs  = pred_probs.reshape(10, cell_num, cell_num)
        each_pos_x, each_pos_y, _, _ = np.split(
            pred_pos.reshape(10, cell_num, cell_num, feat_no),
            [2, 4, 6], axis=3
        )
        results = []
        for frame_idx in range(10):
            p_conf = each_probs[frame_idx]
            p_cell_x = each_pos_x[frame_idx]
            p_cell_y = each_pos_y[frame_idx]
            nms_preds = non_max_suppression(
                p_conf, p_cell_x, p_cell_y,
                conf_threshold=conf_threshold, dis_tolerance=20
            )
            results.extend(nms_preds)
        return results

    # ── Pipeline threads ──────────────────────────────────────────────────────

    def _preprocess_loop(self):
        # Warmup Numba JIT
        dummy_concat = np.zeros((self.track_size, self.imgsz, self.imgsz), dtype=np.uint8)
        fast_median_10(dummy_concat)

        while self.running:
            try:
                input_np, timing = self._preprocess()
                with self.perf_lock:
                    self.perf_metrics['pre_count'] += 1
                    self.perf_metrics['pre_pad']    += timing['pad']
                    self.perf_metrics['pre_stack']  += timing['stack']
                    self.perf_metrics['pre_median'] += timing['median']
                    self.perf_metrics['pre_math']   += timing['math']
                try:
                    self.infer_q.put_nowait(input_np)
                except queue.Full:
                    pass  # drop if DLA can't keep up
            except Exception as e:
                print(f"[WARN] Preprocess error: {e}")

        self.infer_q.put(None)  # EOS

    def _inference_loop(self):
        pending_metadata = {}
        batches_count = [0]

        def fetcher_thread():
            received = 0
            eos_seen = False
            while True:
                req_id, outputs = self.model.get_results()
                if req_id == -1:
                    eos_seen = True
                    if eos_seen and received >= batches_count[0]:
                        break
                    continue
                output_np_copy = outputs[2].view(np.float32).copy()
                self.result_q.put(output_np_copy)
                with self.perf_lock:
                    self.perf_metrics['inf_results_count'] += 1
                    # Retrieve enqueue timestamp and calculate actual inference time
                    start_t = self.infer_start_times.pop(req_id, None)
                    if start_t is not None:
                        self.perf_metrics['inf_time_total'] += (time.time() - start_t)
                received += 1
                if eos_seen and received >= batches_count[0]:
                    break
            self.result_q.put(None)

        fetch_t = threading.Thread(target=fetcher_thread, daemon=True)
        fetch_t.start()

        while True:
            item = self.infer_q.get()
            if item is None:
                self.model.enqueue(np.zeros(0, dtype=np.uint8), -1)
                break
            batch_idx = batches_count[0]
            with self.perf_lock:
                self.infer_start_times[batch_idx] = time.time()
            self.model.enqueue(item, batch_idx)
            batches_count[0] += 1

        fetch_t.join()

    def _postprocess_loop(self, report_interval: float = 1.0):
        last_time     = time.time()
        start_time    = time.time()
        frames_count  = 0
        warmup_done   = False

        while True:
            item = self.result_q.get()
            if item is None:
                break

            t0 = time.time()
            self._postprocess(item)
            t1 = time.time()

            with self.perf_lock:
                self.perf_metrics['post_count'] += 1
                self.perf_metrics['post_time']  += (t1 - t0)

            frames_count += self.track_size
            curr_time = time.time()
            elapsed   = curr_time - last_time

            if elapsed >= report_interval:
                with self.perf_lock:
                    m = self.perf_metrics.copy()
                    self._reset_metrics()

                frames_count = 0
                last_time    = curr_time

                # Warmup window: discard (DLA hardware init overhead)
                if not warmup_done:
                    elapsed_total = curr_time - start_time
                    if elapsed_total >= WARMUP_SECS:
                        warmup_done = True
                        print(f"[Benchmark] Warmup done ({WARMUP_SECS}s). Starting measurement...")
                    continue

                # ── Compute per-stage averages ──
                pre_c   = m['pre_count']          or 1
                inf_r   = m['inf_results_count']  or 1
                post_c  = m['post_count']          or 1

                avg_pad    = m['pre_pad']    / pre_c * 1000
                avg_stack  = m['pre_stack']  / pre_c * 1000
                avg_median = m['pre_median'] / pre_c * 1000
                avg_math   = m['pre_math']   / pre_c * 1000
                avg_pre    = avg_pad + avg_stack + avg_median + avg_math

                avg_dla      = elapsed * 1000 / inf_r        # throughput-based (pipeline bottleneck view)
                avg_dla_lat  = (m['inf_time_total'] / inf_r) * 1000  # enqueue→result (includes queue wait)
                avg_post     = m['post_time'] / post_c * 1000

                pipeline_total = avg_pre + avg_dla + avg_post
                system_fps     = inf_r * self.track_size / elapsed

                print("=" * 54)
                print(f"[Sensing Benchmark] FPS: {system_fps:.1f} | "
                      f"InferQ: {self.infer_q.qsize()} | ResultQ: {self.result_q.qsize()}")
                print(f"[Pipeline Latency (ms)] Total: {pipeline_total:.2f}")
                print(f"  -> Preprocess: {avg_pre:.2f}  "
                      f"(Pad:{avg_pad:.1f}, Stack:{avg_stack:.1f}, "
                      f"Median:{avg_median:.1f}, Math:{avg_math:.1f})")
                print(f"  -> DLA Inference: {avg_dla:.2f}  "
                      f"({inf_r} batches/{elapsed:.2f}s, "
                      f"e2e_latency={avg_dla_lat:.1f}ms)")
                print(f"  -> Postprocess: {avg_post:.2f}")
                print("=" * 54)

                self.records.append({
                    'fps': round(system_fps, 2),
                    'pipeline_total': round(pipeline_total, 2),
                    'pre_total': round(avg_pre, 2),
                    'pre_pad': round(avg_pad, 2),
                    'pre_stack': round(avg_stack, 2),
                    'pre_median': round(avg_median, 2),
                    'pre_math': round(avg_math, 2),
                    'dla': round(avg_dla, 2),
                    'dla_e2e_latency': round(avg_dla_lat, 2),
                    'post': round(avg_post, 2),
                    'inf_results': inf_r,
                    'elapsed': round(elapsed, 3),
                })

                # Stop after duration
                if curr_time - start_time >= WARMUP_SECS + self.duration:
                    self.running = False
                    break

    # ── Run ───────────────────────────────────────────────────────────────────

    def run(self):
        self.running = True

        threads = [
            threading.Thread(target=self._preprocess_loop, name="preprocess"),
            threading.Thread(target=self._inference_loop,  name="inference"),
            threading.Thread(target=self._postprocess_loop, name="postprocess"),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self._print_summary()
        if self.csv_path:
            self._export_csv()

    # ── Summary ───────────────────────────────────────────────────────────────

    def _print_summary(self):
        if not self.records:
            print("[Summary] No records collected.")
            return

        def col(k): return [r[k] for r in self.records]
        def p95(vals): return sorted(vals)[int(len(vals) * 0.95)]

        print("\n" + "=" * 60)
        print("  SENSING PIPELINE BENCHMARK — FINAL SUMMARY")
        print(f"  Model:    {self.model_path}")
        print(f"  Windows:  {len(self.records)} × 1s")
        print(f"  DLA nbThreads: {self.nb_threads}")
        print("=" * 60)

        def row(label, vals):
            print(f"  {label:<35s}: "
                  f"mean={statistics.mean(vals):7.2f}  "
                  f"p50={statistics.median(vals):7.2f}  "
                  f"p95={p95(vals):7.2f}  "
                  f"max={max(vals):7.2f}")

        print("\n[Throughput]")
        row("FPS (frames/s)", col('fps'))

        print("\n[Pipeline Latency (ms)]")
        row("Total Pipeline",          col('pipeline_total'))
        row("  Preprocess (total)",    col('pre_total'))
        row("    Pad/Resize",          col('pre_pad'))
        row("    Stack",               col('pre_stack'))
        row("    Median",              col('pre_median'))
        row("    Math",                col('pre_math'))
        row("  DLA Inference (throughput)", col('dla'))
        row("  DLA e2e latency (w/ queue)", col('dla_e2e_latency'))
        row("  Postprocess (NMS)",     col('post'))

        # Stage breakdown
        pre_mean = statistics.mean(col('pre_total'))
        dla_mean = statistics.mean(col('dla'))
        pst_mean = statistics.mean(col('post'))
        total    = pre_mean + dla_mean + pst_mean
        print("\n[Stage Breakdown]")
        print(f"  Preprocess  : {pre_mean/total*100:5.1f}%  ({pre_mean:.2f} ms)")
        print(f"  DLA         : {dla_mean/total*100:5.1f}%  ({dla_mean:.2f} ms)")
        print(f"  Postprocess : {pst_mean/total*100:5.1f}%  ({pst_mean:.2f} ms)")
        print("=" * 60)

    def _export_csv(self):
        Path(self.csv_path).parent.mkdir(parents=True, exist_ok=True)
        fields = ['fps', 'pipeline_total', 'pre_total', 'pre_pad', 'pre_stack',
                  'pre_median', 'pre_math', 'dla', 'post', 'inf_results', 'elapsed']
        with open(self.csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(self.records)
        print(f"\n[CSV] Saved {len(self.records)} rows → {self.csv_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Sensing Pipeline Benchmark with Dummy Input (no camera, no MQTT)"
    )
    parser.add_argument('--model',      default=DEFAULT_MODEL,
                        help=f'DLA model path (default: {DEFAULT_MODEL})')
    parser.add_argument('--duration',   default=DEFAULT_DURATION, type=int,
                        help=f'Measurement duration in seconds after warmup (default: {DEFAULT_DURATION})')
    parser.add_argument('--nb-threads', default=NB_THREADS, type=int,
                        help=f'NeuronInference nbThreads (default: {NB_THREADS})')
    parser.add_argument('--backlog',    default=BACKLOG, type=int,
                        help=f'NeuronInference backlog (default: {BACKLOG})')
    parser.add_argument('--preprocess', choices=['cpu', 'gpu'], default='gpu',
                        help='Preprocessing mode: cpu (Numba JIT) or gpu (OpenCL combined kernel). Default: gpu')
    parser.add_argument('--csv',        default=None,
                        help='Export per-window results to CSV file')
    args = parser.parse_args()

    bench = SensingPipelineBenchmark(
        model_path  = args.model,
        nb_threads  = args.nb_threads,
        backlog     = args.backlog,
        duration    = args.duration,
        csv_path    = args.csv,
        preprocess_mode = args.preprocess,
    )
    bench.run()


if __name__ == '__main__':
    main()
