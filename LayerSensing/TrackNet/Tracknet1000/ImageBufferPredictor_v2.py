import sys
import json
from pathlib import Path
import threading
import time
import queue
from typing import Tuple, List
import logging

import warnings

import cv2
import numpy as np
import torch
from lib.point import Point
import paho.mqtt.client as mqtt
from LayerCamera.CameraSystemC.recorder_module import ImageBuffer

from NeuronModule.neuron_sdk_wrapper_v2 import NeuronInference
import os
DIRNAME = os.path.dirname(os.path.abspath(__file__))
ROOTDIR = os.path.dirname(DIRNAME)
LOGGER = logging.getLogger(__name__)

# ── Numba（選用，CPU fallback） ────────────────────────────────────────────────
try:
    from numba.core.errors import NumbaWarning
    warnings.simplefilter('ignore', category=NumbaWarning)
    from numba import njit, prange
    NUMBA_OK = True
except ImportError:
    NUMBA_OK = False
    LOGGER.warning("[Predictor] Numba not found — numpy fallback for median.")

# ── pyopencl（選用，GPU 加速） ─────────────────────────────────────────────────
try:
    import pyopencl as _cl
    _PYOCL = True
except ImportError:
    _PYOCL = False
    LOGGER.warning("[Predictor] pyopencl not found — GPU preprocess disabled.")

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


# ── pyopencl 合併 Median+Math Kernel（Branchless Sorting Network）──────────────
#        Branchless Sorting Network：29 個固定 comparator（Batcher OEMergesort），
#        取代插入排序，消除 GPU SIMD branch-divergence stall。
#   注意：輸入 buffer 使用 enqueue_copy 確保 Mali GPU cache coherency；
#         輸出 buffer 使用 ALLOC_HOST_PTR mapped 讀取，零額外拷貝。
_OCL_SRC = r"""
/* Branchless swap macro — compiled to native min/max vector instructions */
#define MINMAX(a,b) { uchar _lo = min((a),(b)); uchar _hi = max((a),(b)); (a)=_lo; (b)=_hi; }

__kernel void preprocess10(
    __global const uchar* frames,  /* (N*H*W) uint8,   frame-major */
    __global       float* output,  /* (N*H*W) float32, zero-copy mapped */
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



def non_max_suppression(pred_conf, pred_x, pred_y, conf_threshold=0.5, dis_tolerance=10, stride=8):
    mask = pred_conf >= conf_threshold
    y_coords, x_coords = np.where(mask)
    if len(y_coords) == 0:
        return []

    conf_values = pred_conf[y_coords, x_coords]
    sorted_indices = np.argsort(-conf_values)
    
    sorted_conf_values = conf_values[sorted_indices]
    sorted_y = y_coords[sorted_indices]
    sorted_x = x_coords[sorted_indices]

    keep = []
    result = []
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
        if len(keep) > 0:
            keep_arr = np.array(keep)
            dists_sq = (keep_arr[:, 0] - cx)**2 + (keep_arr[:, 1] - cy)**2
            if np.any(dists_sq < dis_tolerance**2):
                is_far_enough = False

        if is_far_enough:
            keep.append((cx, cy, conf))
            result.append((sorted_x[i], sorted_y[i], conf))

    return result

class ImageBufferPredictor:
    def __init__(self, weight: str, image_buffer: ImageBuffer, output_width: int = None,
                 output_height: int = None, mqttc: mqtt.Client = None, data_handler = None,
                 path: str = None, save_pred_images: bool = False, use_nms: bool = True,
                 preprocess_mode: str = 'gpu'):

        self.save_dir = path

        # ── 先賦值常數，確保 _init_ocl() 可存取 ──
        self.track_size = 10
        self.imgsz = 640

        cv2.ocl.setUseOpenCL(True)
        LOGGER.info(f'[Predictor] OpenCV OpenCL enabled: {cv2.ocl.useOpenCL()}')
        LOGGER.info(f'[Predictor] Preprocess mode: {preprocess_mode}')

        # 初始化 pyopencl 合併 Median+Math Kernel
        self._ocl_ok = False
        if preprocess_mode == 'gpu' and _PYOCL:
            self._init_ocl()

        # [修改] 初始化 Neuron Model 取代 AutoBackend
        LOGGER.info(f'[Predictor] Loading Neuron Model: {weight}')
        try:
            self.model = NeuronInference(weight, nbThreads=4, backlog=2048)
        except Exception as e:
            LOGGER.info(f'[Predictor] Loading Neuron Model Failed...')
            sys.exit(1)

        self.output_width = output_width
        self.output_height = output_height

        self.mqttc = mqttc
        self.data_handler = data_handler
        self.image_buffer = image_buffer

        self.save_pred_images = save_pred_images
        self.use_nms = use_nms
        self._frame_cache = {}

        self.infer_q = queue.Queue(maxsize=512)
        self.result_q = queue.Queue(maxsize=512)
        self._stopper = threading.Event()

        self.perf_metrics = {
            'pre_count': 0, 'pre_pad': 0.0, 'pre_stack': 0.0, 'pre_median': 0.0, 'pre_math': 0.0,
            'inf_results_count': 0,  # 窗格內收到的結果數，用於吞吐量反推 DLA 延遲
            'post_count': 0, 'post_time': 0.0,
        }
        self.perf_lock = threading.Lock()

    def start(self):
        LOGGER.info("[Predictor] Start")
        self.running = True
        self.threads = [
            threading.Thread(target=self._preprocess_loop),
            threading.Thread(target=self._inference_loop),
            threading.Thread(target=self._postprocess_loop),
        ]
        for t in self.threads:
            t.start()
        for t in self.threads:
            t.join() 
            
        self.threads.clear()
        if hasattr(self, 'model'):
            del self.model
            
        LOGGER.info("[Predictor] All threads finished and resources released.")

    def stop(self):
        self.running = False

    # ── OCL kernel 初始化 ─────────────────────────────────────────────────────

    def _init_ocl(self):
        """編譯 preprocess10 kernel；預分配 Zero-Copy host-mapped buffers。"""
        try:
            platforms = _cl.get_platforms()
            device = None
            for p in platforms:
                devs = p.get_devices(device_type=_cl.device_type.GPU)
                if devs:
                    device = devs[0]
                    break
            if device is None:
                LOGGER.warning("[OCL] No GPU device found — Numba fallback.")
                return
            self._ocl_ctx   = _cl.Context([device])
            self._ocl_queue = _cl.CommandQueue(self._ocl_ctx)
            prog = _cl.Program(self._ocl_ctx, _OCL_SRC).build()
            self._ocl_k = prog.preprocess10

            mf = _cl.mem_flags
            n_in  = self.track_size * self.imgsz * self.imgsz          # uint8 bytes
            n_out = self.track_size * self.imgsz * self.imgsz * 4      # float32 bytes
            # 輸入：標準 device buffer + 預分配 staging array（避免每次 np.stack）
            self._ocl_in_buf   = _cl.Buffer(self._ocl_ctx,
                                             mf.READ_ONLY,
                                             size=n_in)
            self._ocl_in_stage = np.empty(
                (self.track_size, self.imgsz, self.imgsz), dtype=np.uint8)
            # 輸出：ALLOC_HOST_PTR + 一次性 map（GPU 寫入，CPU 直接讀取）
            self._ocl_out_buf  = _cl.Buffer(self._ocl_ctx,
                                             mf.WRITE_ONLY | mf.ALLOC_HOST_PTR,
                                             size=n_out)
            self._ocl_out_map, _ev = _cl.enqueue_map_buffer(
                self._ocl_queue, self._ocl_out_buf,
                _cl.map_flags.READ,
                0, (self.track_size, self.imgsz, self.imgsz), np.float32,
                is_blocking=True)

            # Warmup：觸發 JIT 編譯，避免首次推論延遲
            _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)
            self._ocl_k(self._ocl_queue, (self.imgsz, self.imgsz), None,
                        self._ocl_in_buf, self._ocl_out_buf,
                        np.int32(self.track_size),
                        np.int32(self.imgsz), np.int32(self.imgsz))
            self._ocl_queue.finish()
            self._ocl_ok = True
            LOGGER.info(f"[OCL] preprocess10 kernel ready on: {device.name}")
            LOGGER.info(f"[OCL] Branchless Sort active; "
                        f"input enqueue_copy ({n_in//1024//1024}MB), "
                        f"output mapped ({n_out//1024//1024}MB float32)")
        except Exception as e:
            LOGGER.warning(f"[OCL] Init failed ({e}) — Numba fallback.")

    # ── OCL 合併 Median+Math dispatch ─────────────────────────────────────────

    def _ocl_preprocess10(self, frames: list) -> np.ndarray:
        """[M2] GPU dispatch：branchless sort → median → subtract → /255。

        輸入：將 frames 寫入預分配 staging array，
              再以 enqueue_copy 推送至 GPU（cache coherency 保障）。
        輸出：GPU 寫入 ALLOC_HOST_PTR mapped buffer，
              CPU 透過 mapped pointer 直讀，無額外拷貝。

        Returns contiguous float32 array，shape (1, track_size, imgsz, imgsz)。
        """
        for i, f in enumerate(frames):
            self._ocl_in_stage[i] = f

        # enqueue_copy 確保 GPU 讀取最新資料（cache-coherent）
        _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)

        # 單次 kernel dispatch（M2 branchless sort + median + math）
        self._ocl_k(self._ocl_queue, (self.imgsz, self.imgsz), None,
                    self._ocl_in_buf, self._ocl_out_buf,
                    np.int32(self.track_size),
                    np.int32(self.imgsz), np.int32(self.imgsz))
        self._ocl_queue.finish()

        # 從 mapped output buffer 讀取（GPU 寫入，CPU 直讀，無額外 copy）
        return self._ocl_out_map[np.newaxis].copy()  # (1, track_size, H, W) float32

    # ── Preprocess loop ───────────────────────────────────────────────────────

    def _preprocess_loop(self):
        # Warmup Numba JIT（僅在 NUMBA_OK 且非 GPU 路徑時有意義）
        if NUMBA_OK and not self._ocl_ok:
            try:
                dummy_concat = np.zeros(
                    (self.track_size, self.imgsz, self.imgsz), dtype=np.uint8)
                fast_median_10(dummy_concat)
            except Exception as e:
                LOGGER.warning(f"Fast median JIT warmup error: {e}")

        while self.running:
            try:
                input_np, fids, timestamps, timing = self._preprocess()
                
                with self.perf_lock:
                    self.perf_metrics['pre_count'] += 1
                    # pre_wait（Camera Layer 等待）不在 Sensing Layer 分析範圍內，不累加
                    self.perf_metrics['pre_pad'] += timing['pad_only']
                    self.perf_metrics['pre_stack'] += timing['stack']
                    self.perf_metrics['pre_median'] += timing['median']
                    self.perf_metrics['pre_math'] += timing['math']

                try:
                    self.infer_q.put_nowait((input_np, (fids, timestamps)))
                except queue.Full:
                    LOGGER.warning("[Predictor] infer_q 已滿，無法放入新資料")
                if not self.running:
                    self.infer_q.put(None)
            except Exception as e:
                LOGGER.warning(f"Preprocess loop error: {e}")

    def _preprocess(self) -> Tuple[np.ndarray, List[int], List[float], dict]:
        frames, fids, timestamps = [], [], []
        timing = {}
        
        t_wait_total = 0.0
        t_pad_total = 0.0

        while len(frames) < self.track_size:
            t_w_s = time.time()
            frame = self.image_buffer.pop(True)
            t_w_e = time.time()
            t_wait_total += (t_w_e - t_w_s)
            
            if frame.is_eos:
                self.stop()
                self.data_handler.publish("tracknet", json.dumps({"linear": [], "EOF": True}))
                break

            t_pad_s = time.time()
            self.output_height, self.output_width = frame.image.shape[:2]

            if self.save_pred_images:
                self._frame_cache[frame.index] = frame.image.copy()
            img = frame.image
            # 注意：GStreamer capsfilter 已設定 GRAY8 輸出，
            # frame.image 進入時即為單通道 (H, W)，無需 cvtColor。
            # CPU Padding / Resize
            h, w = img.shape[:2]
            sq = max(h, w)
            padded = np.zeros((sq, sq), dtype=np.uint8)
            padded[:h, :w] = img
            frames.append(cv2.resize(padded, (self.imgsz, self.imgsz),
                                     interpolation=cv2.INTER_LINEAR))
            fids.append(frame.index)
            timestamps.append(frame.timestamp)
            t_pad_e = time.time()
            t_pad_total += (t_pad_e - t_pad_s)

        timing['wait_only'] = t_wait_total
        timing['pad_only'] = t_pad_total

        if len(frames) < self.track_size:
            t_pad_s = time.time()
            for _ in range(self.track_size - len(frames)):
                img = np.zeros((self.imgsz, self.imgsz), dtype=np.uint8)
                frames.append(img)
                fids.append(-1)
                timestamps.append(-1)
            t_pad_e = time.time()
            timing['pad_only'] += (t_pad_e - t_pad_s)

        t_stack_s = time.time()
        img_concat = np.stack(frames, axis=0)
        t_stack_e = time.time()
        timing['stack'] = t_stack_e - t_stack_s

        if self._ocl_ok:
            # ── GPU 路徑：Median + Math 合併於一次 kernel dispatch ──────────
            t_median_s = time.time()
            input_data = self._ocl_preprocess10(frames)
            t_median = time.time() - t_median_s
            timing['median'] = t_median
            timing['math'] = 0.0   # 已吸收進 GPU kernel
        else:
            # ── CPU 路徑：Numba median + numpy math ─────────────────────────
            t_median_s = time.time()
            median_val = fast_median_10(img_concat)
            t_median_e = time.time()
            timing['median'] = t_median_e - t_median_s

            t_math_s = time.time()
            input_data = np.empty(
                (1, self.track_size, self.imgsz, self.imgsz), dtype=np.float32)
            for i in range(self.track_size):
                diff = cv2.subtract(frames[i], median_val)
                np.multiply(diff, 1.0/255.0, out=input_data[0, i], dtype=np.float32)
            input_data = np.ascontiguousarray(input_data)
            t_math_e = time.time()
            timing['math'] = t_math_e - t_math_s

        return input_data, fids, timestamps, timing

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

                meta = pending_metadata.pop(req_id, None)
                if meta is not None:
                    output_np_copy = outputs[2].view(np.float32).copy()
                    self.result_q.put((output_np_copy, meta))

                with self.perf_lock:
                    self.perf_metrics['inf_results_count'] += 1

                received += 1
                if eos_seen and received >= batches_count[0]:
                    break
            self.result_q.put(None)

        fetch_t = threading.Thread(target=fetcher_thread)
        fetch_t.start()

        while True:
            try:
                item = self.infer_q.get()
                if item is None:
                    self.model.enqueue(np.zeros(0, dtype=np.uint8), -1)
                    break

                input_np, meta = item
                batch_idx = batches_count[0]
                pending_metadata[batch_idx] = meta
                self.model.enqueue(input_np, batch_idx)
                batches_count[0] += 1

            except Exception as e:
                LOGGER.warning(f"Inference loop error: {e}")
                
        fetch_t.join()

    def _postprocess_loop(self):
        frames_since_report = 0
        last_time = time.time()
        while True:
            try:
                item = self.result_q.get()
                if item is None:
                    break
                    
                output_np, meta = item

                t0 = time.time()
                self._postprocess(output_np, meta)
                t1 = time.time()
                
                with self.perf_lock:
                    self.perf_metrics['post_count'] += 1
                    self.perf_metrics['post_time'] += (t1 - t0)

                frames_since_report += self.track_size
                curr_time = time.time()
                elapsed = curr_time - last_time
                
                if elapsed >= 1.0:
                    with self.perf_lock:
                        m = self.perf_metrics.copy()
                        for k in self.perf_metrics:
                            if isinstance(self.perf_metrics[k], int): self.perf_metrics[k] = 0
                            else: self.perf_metrics[k] = 0.0
                    
                    system_fps = frames_since_report / elapsed
                    
                    pre_c = m['pre_count'] if m['pre_count'] > 0 else 1
                    avg_pre = (m['pre_pad'] + m['pre_stack'] + m['pre_median'] + m['pre_math']) / pre_c * 1000
                    avg_pad = m['pre_pad'] / pre_c * 1000
                    avg_stack = m['pre_stack'] / pre_c * 1000
                    avg_median = m['pre_median'] / pre_c * 1000
                    avg_math = m['pre_math'] / pre_c * 1000
                    
                    # DLA per-batch 延遲 = 窗格時長 / 收到結果數（吞吐量反推）
                    inf_r = m['inf_results_count'] if m['inf_results_count'] > 0 else 1
                    avg_dla = elapsed * 1000 / inf_r

                    post_c = m['post_count'] if m['post_count'] > 0 else 1
                    avg_post = m['post_time'] / post_c * 1000

                    # Sensing Layer Pipeline 總延遲（不含 camera buffer 等待）
                    sensing_pipeline_ms = avg_pre + avg_dla + avg_post

                    try:
                        infer_q_sz = self.infer_q.qsize()
                        result_q_sz = self.result_q.qsize()
                    except:
                        infer_q_sz, result_q_sz = 0, 0

                    LOGGER.info("==================================================")
                    LOGGER.info(f"[Sensing Layer] FPS: {system_fps:.2f}")
                    LOGGER.info(f"[Queue] InferQ: {infer_q_sz} | ResultQ: {result_q_sz}")
                    LOGGER.info(f"[Pipeline Latency (ms)] Total: {sensing_pipeline_ms:.2f}")
                    ocl_tag = 'OCL-GPU' if self._ocl_ok else 'CPU-Numba'
                    LOGGER.info(f"  -> Preprocess [{ocl_tag}]: {avg_pre:.2f} "
                                f"(Pad:{avg_pad:.1f}, Stack:{avg_stack:.1f}, "
                                f"Median:{avg_median:.1f}, Math:{avg_math:.1f})")
                    LOGGER.info(f"  -> DLA Inference: {avg_dla:.2f}")
                    LOGGER.info(f"  -> Postprocess: {avg_post:.2f}")
                    LOGGER.info("==================================================")
                    
                    frames_since_report = 0
                    last_time = curr_time
                
            except Exception as e:
                LOGGER.warning(f"Postprocess loop error: {e}")
                raise e


    def pad_to_square(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        size = max(h, w)
        return cv2.copyMakeBorder(img, 0, size - h, 0, size - w, cv2.BORDER_CONSTANT, value=0)

    def _postprocess(self, output_np: np.ndarray, meta:Tuple[List[int], List[float]]):
        fids, timestamps = meta

        conf_threshold = 0.5
        nc = 1
        feat_no = 8
        cell_num = 80
        stride = 8
        
        # [修改] 改為 NumPy 操作，避免 PyTorch 開銷
        feats = output_np.reshape(9, 64000)
        
        pred_distri = feats[:feat_no, :]
        pred_probs = feats[feat_no:, :]
        
        pred_probs = pred_probs.T
        pred_pos = pred_distri.T

        each_probs = pred_probs.reshape(10, cell_num, cell_num)
        each_pos_x, each_pos_y, each_pos_nx, each_pos_ny = np.split(
            pred_pos.reshape(10, cell_num, cell_num, feat_no), 
            [2, 4, 6], axis=3
        )

        frame_preds = []
        metadata = []
        for frame_idx in range(10):
            p_cell_x = each_pos_x[frame_idx]
            p_cell_y = each_pos_y[frame_idx]
            p_cell_nx = each_pos_nx[frame_idx]
            p_cell_ny = each_pos_ny[frame_idx]
            fid = fids[frame_idx]
            timestamp = timestamps[frame_idx]
            center = 0.5

            p_conf = each_probs[frame_idx]
            pred_local = []
            if self.use_nms:
                nms_preds = non_max_suppression(p_conf, p_cell_x, p_cell_y, conf_threshold=conf_threshold, dis_tolerance=20)

                for pred in nms_preds:
                    max_x, max_y, max_conf = pred
                    pred_x = max_x*stride + (center*stride-p_cell_x[int(max_y)][int(max_x)][0]+p_cell_x[int(max_y)][int(max_x)][1])
                    pred_y = max_y*stride + (center*stride-p_cell_y[int(max_y)][int(max_x)][0]+p_cell_y[int(max_y)][int(max_x)][1])

                    if fid != -1:
                        real_result = self.convert_coord_to_original_ratio(coord=(pred_x.item(), pred_y.item(), max_conf))
                        frame_preds.append(real_result)
                        metadata.append((fid, timestamp))
                        if self.save_pred_images:
                            pred_local.append(real_result)
            else:
                p_conf_masked = p_conf * (p_conf >= conf_threshold).astype(np.float32)
                max_position = np.argmax(p_conf_masked)
                max_y, max_x = np.unravel_index(max_position, p_conf.shape)
                max_conf = p_conf[max_y, max_x].item()
                if max_conf < conf_threshold:
                    continue

                pred_x = max_x*stride + (center*stride-p_cell_x[max_y][max_x][0]+p_cell_x[max_y][max_x][1])
                pred_y = max_y*stride + (center*stride-p_cell_y[max_y][max_x][0]+p_cell_y[max_y][max_x][1])
                if fid != -1:
                    real_result = self.convert_coord_to_original_ratio(coord=(pred_x.item(), pred_y.item(), max_conf))
                    frame_preds.append(real_result)
                    metadata.append((fid, timestamp))
                    if self.save_pred_images:
                        pred_local.append(real_result)
            
            if self.save_pred_images:
                img = self._frame_cache.get(fid)
                self.save_image_with_points(pred_local, img, f"{self.save_dir}/{fid}.png")

        result = (frame_preds, metadata)
        if self.mqttc is not None:
            self._publishPoints((frame_preds, metadata) if self.use_nms else (frame_preds[:1], metadata[:1]))
        return result

    def convert_coord_to_original_ratio(self, coord: Tuple[float, float, float], model_input_size: int = 640) -> Tuple[float, float, float]:
        x, y, conf = coord
        size = max(self.output_width, self.output_height)
        scale = size / model_input_size
        x_orig = x * scale
        y_orig = y * scale
        x_orig = max(0, min(self.output_width - 1, x_orig))
        y_orig = max(0, min(self.output_height - 1, y_orig))
        return (x_orig, y_orig, conf)

    def _publishPoints(self, resultItems):
        (frame_preds, metadata) = resultItems
        points = []
        for i in range(len(frame_preds)):
            (output_x, output_y, output_conf) = frame_preds[i]
            (fid, timestamp) = metadata[i]

            points.append(Point(
                fid=fid,
                timestamp=timestamp,
                visibility=output_conf>=0.5,
                x=output_x,
                y=output_y,
                ))
        payload = {"linear": [p.toJson() for p in points]}
        self.data_handler.publish("tracknet", json.dumps(payload))

    def save_image_with_points(self, points: List[Tuple[float, float, float]], image: np.ndarray, save_path: str):
        img_vis = image.copy()
        if img_vis.ndim == 2:
            img_vis = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)

        for x, y, conf in points:
            if conf < 0.5:
                color = (0, 0, 255)  
            else:
                color = (0, 255, 0) 

            center = (int(x), int(y))
            cv2.circle(img_vis, center, radius=3, color=color, thickness=-1)

        cv2.imwrite(save_path, img_vis)