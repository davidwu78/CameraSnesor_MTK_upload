#!/usr/bin/env python3
"""
benchmark_single_thread.py
==============================
以 Dummy Input 完整模擬 ImageBufferPredictor_v2 的三階段，
但不使用 thread 與 infer_q/result_q，為 Single-thread Sequential 版本。

量測目標（Sensing Layer）：
  [Preprocess] → [DLA Inference] → [Postprocess]

Usage（在容器內執行）:
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_single_thread.py

    # 自訂參數
    micromamba run -n camerasensor python3 /app/evaluation/benchmark_single_thread.py \
        --model /app/LayerSensing/TrackNet/Tracknet1000/weights/best.tflite.mdla3.dla \
        --duration 30 \
        --nb-threads 1 \
        --csv /app/evaluation/results/sensing_benchmark_single.csv
"""

import sys
import os
import time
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
DEFAULT_DURATION = 15        # seconds to run after warmup
WARMUP_SECS      = 10       # discard first N seconds (same as pipeline benchmark)
TRACK_SIZE       = 10       # frames per batch
IMGSZ            = 640      # model input size
FRAME_H, FRAME_W = 480, 640 # dummy camera resolution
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
_OCL_SRC = r"""
/* Branchless swap macro — compiled to native min/max vector instructions */
#define MINMAX(a,b) { uchar _lo = min((a),(b)); uchar _hi = max((a),(b)); (a)=_lo; (b)=_hi; }

__kernel void preprocess10(
    __global const uchar* frames,
    __global       float* output,
    const int N, const int H, const int W
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;
    int pixel  = y * W + x;
    int stride = H * W;

    uchar orig0 = frames[0*stride+pixel]; uchar orig1 = frames[1*stride+pixel];
    uchar orig2 = frames[2*stride+pixel]; uchar orig3 = frames[3*stride+pixel];
    uchar orig4 = frames[4*stride+pixel]; uchar orig5 = frames[5*stride+pixel];
    uchar orig6 = frames[6*stride+pixel]; uchar orig7 = frames[7*stride+pixel];
    uchar orig8 = frames[8*stride+pixel]; uchar orig9 = frames[9*stride+pixel];

    uchar a0=orig0,a1=orig1,a2=orig2,a3=orig3,a4=orig4;
    uchar a5=orig5,a6=orig6,a7=orig7,a8=orig8,a9=orig9;

    MINMAX(a0,a5); MINMAX(a1,a6); MINMAX(a2,a7); MINMAX(a3,a8); MINMAX(a4,a9);
    MINMAX(a0,a3); MINMAX(a1,a4); MINMAX(a5,a8); MINMAX(a6,a9);
    MINMAX(a0,a2); MINMAX(a3,a6); MINMAX(a7,a9);
    MINMAX(a0,a1); MINMAX(a2,a4); MINMAX(a5,a7); MINMAX(a8,a9);
    MINMAX(a1,a2); MINMAX(a3,a5); MINMAX(a4,a6); MINMAX(a7,a8);
    MINMAX(a1,a3); MINMAX(a2,a5); MINMAX(a4,a7); MINMAX(a6,a8);
    MINMAX(a2,a3); MINMAX(a5,a6);
    MINMAX(a3,a4); MINMAX(a5,a6); MINMAX(a4,a5);
    uchar med = a5;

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

class SingleThreadBenchmark:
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

        self._reset_metrics()
        self.records = []

    def _reset_metrics(self):
        self.perf_metrics = {
            'count': 0,
            'pre_pad': 0.0, 'pre_stack': 0.0, 'pre_median': 0.0, 'pre_math': 0.0,
            'inf_time_total': 0.0,
            'post_time': 0.0,
        }

    def _generate_dummy_frame(self) -> np.ndarray:
        return np.random.randint(0, 255, (FRAME_H, FRAME_W), dtype=np.uint8)

    def _init_ocl(self):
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
            n_in  = TRACK_SIZE * IMGSZ * IMGSZ
            n_out = TRACK_SIZE * IMGSZ * IMGSZ * 4
            self._ocl_in_buf   = _cl.Buffer(self._ocl_ctx, mf.READ_ONLY, size=n_in)
            self._ocl_in_stage = np.empty((TRACK_SIZE, IMGSZ, IMGSZ), dtype=np.uint8)
            self._ocl_out_buf  = _cl.Buffer(self._ocl_ctx, mf.WRITE_ONLY | mf.ALLOC_HOST_PTR, size=n_out)
            self._ocl_out_map, _ev = _cl.enqueue_map_buffer(
                self._ocl_queue, self._ocl_out_buf,
                _cl.map_flags.READ,
                0, (TRACK_SIZE, IMGSZ, IMGSZ), np.float32,
                is_blocking=True)

            _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)
            self._ocl_k(self._ocl_queue, (IMGSZ, IMGSZ), None,
                        self._ocl_in_buf, self._ocl_out_buf,
                        np.int32(TRACK_SIZE), np.int32(IMGSZ), np.int32(IMGSZ))
            self._ocl_queue.finish()
            self._ocl_ok = True
            print(f"[OCL] preprocess10 kernel ready on: {device.name}")
        except Exception as e:
            print(f"[OCL] Init failed ({e}) — Numba fallback.")

    def _ocl_preprocess10(self, frames: list) -> np.ndarray:
        for i, f in enumerate(frames):
            self._ocl_in_stage[i] = f
        _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)
        self._ocl_k(self._ocl_queue, (IMGSZ, IMGSZ), None,
                    self._ocl_in_buf, self._ocl_out_buf,
                    np.int32(TRACK_SIZE), np.int32(IMGSZ), np.int32(IMGSZ))
        self._ocl_queue.finish()
        return self._ocl_out_map[np.newaxis].copy()

    def _preprocess(self):
        frames = []
        t_pad_total = 0.0

        for _ in range(self.track_size):
            img = self._generate_dummy_frame()
            t_pad_s = time.time()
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
            t_median_s = time.time()
            input_data = self._ocl_preprocess10(frames)
            t_median = time.time() - t_median_s
            t_math = 0.0
        else:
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

    def _benchmark_loop(self):
        if NUMBA_OK:
            dummy_concat = np.zeros((self.track_size, self.imgsz, self.imgsz), dtype=np.uint8)
            fast_median_10(dummy_concat)

        batch_idx = 0
        last_report_time = time.time()
        start_time = time.time()
        warmup_done = False
        report_interval = 1.0

        while True:
            # 1. Preprocess
            input_np, timing = self._preprocess()
            
            # 2. Inference (Synchronous: enqueue → block until result)
            inf_start = time.time()
            self.model.enqueue(input_np, batch_idx)
            req_id, outputs = self.model.get_results()
            inf_time = time.time() - inf_start

            # Guard: get_results() should never return EOS here, but protect anyway
            if req_id == -1 or outputs is None:
                print("[WARN] Unexpected EOS signal from get_results(), skipping.")
                continue

            # 3. Postprocess
            post_start = time.time()
            output_np_copy = outputs[2].view(np.float32).copy()
            self._postprocess(output_np_copy)
            post_time = time.time() - post_start

            self.perf_metrics['count'] += 1
            self.perf_metrics['pre_pad']    += timing['pad']
            self.perf_metrics['pre_stack']  += timing['stack']
            self.perf_metrics['pre_median'] += timing['median']
            self.perf_metrics['pre_math']   += timing['math']
            self.perf_metrics['inf_time_total'] += inf_time
            self.perf_metrics['post_time']  += post_time

            batch_idx += 1
            curr_time = time.time()
            elapsed_since_report = curr_time - last_report_time

            if elapsed_since_report >= report_interval:
                m = self.perf_metrics.copy()
                self._reset_metrics()
                last_report_time = curr_time

                if not warmup_done:
                    if curr_time - start_time >= WARMUP_SECS:
                        warmup_done = True
                        print(f"[Benchmark] Warmup done ({WARMUP_SECS}s). Starting measurement...")
                    continue

                count = m['count'] or 1
                avg_pad    = m['pre_pad'] / count * 1000
                avg_stack  = m['pre_stack'] / count * 1000
                avg_median = m['pre_median'] / count * 1000
                avg_math   = m['pre_math'] / count * 1000
                avg_pre    = avg_pad + avg_stack + avg_median + avg_math

                avg_dla    = m['inf_time_total'] / count * 1000
                avg_post   = m['post_time'] / count * 1000

                pipeline_total = avg_pre + avg_dla + avg_post
                system_fps     = count * self.track_size / elapsed_since_report

                print("=" * 54)
                print(f"[Single-Thread Benchmark] FPS: {system_fps:.1f}")
                print(f"[Pipeline Latency (ms)] Total: {pipeline_total:.2f} (Sequential)")
                print(f"  -> Preprocess: {avg_pre:.2f}  "
                      f"(Pad:{avg_pad:.1f}, Stack:{avg_stack:.1f}, "
                      f"Median:{avg_median:.1f}, Math:{avg_math:.1f})")
                print(f"  -> DLA Inference: {avg_dla:.2f}  "
                      f"({count} batches/{elapsed_since_report:.2f}s)")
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
                    'post': round(avg_post, 2),
                    'inf_results': count,
                    'elapsed': round(elapsed_since_report, 3),
                })

                if curr_time - start_time >= WARMUP_SECS + self.duration:
                    break

        # No EOS signal needed: NeuronRuntimeV2_release() in destructor handles cleanup.

    def run(self):
        self._benchmark_loop()
        self._print_summary()
        if self.csv_path:
            self._export_csv()

    def _print_summary(self):
        if not self.records:
            print("[Summary] No records collected.")
            return

        def col(k): return [r[k] for r in self.records]
        def p95(vals): return sorted(vals)[int(len(vals) * 0.95)]

        print("\n" + "=" * 60)
        print("  SINGLE-THREAD BENCHMARK — FINAL SUMMARY")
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
        row("Total Latency (Sequential)", col('pipeline_total'))
        row("  Preprocess (total)",    col('pre_total'))
        row("    Pad/Resize",          col('pre_pad'))
        row("    Stack",               col('pre_stack'))
        row("    Median",              col('pre_median'))
        row("    Math",                col('pre_math'))
        row("  DLA Inference",         col('dla'))
        row("  Postprocess (NMS)",     col('post'))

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

def main():
    parser = argparse.ArgumentParser(
        description="Single-Thread Benchmark with Dummy Input (Sequential, No Pipeline)"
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
                        help='Preprocessing mode: cpu or gpu. Default: gpu')
    parser.add_argument('--csv',        default=None,
                        help='Export per-window results to CSV file')
    args = parser.parse_args()

    bench = SingleThreadBenchmark(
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
