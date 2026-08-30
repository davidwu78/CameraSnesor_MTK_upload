"""
Tracknet1000 DLA Accuracy Benchmark (MDLA / Neuron SDK V2) - GPU Preprocess Version

與原本 benchmark_DLA_Acc.py 相同，但使用 OpenCL (Mali GPU) 進行 Median + Math 的加速計算，
以及使用 CPU NumPy 進行 Pad/Resize，以符合 benchmark_sensing_pipeline.py 中的驗證。
"""
import argparse
import math
import os
import sys
import threading
from glob import glob

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import warnings

# ─── 路徑設定 ──────────────────────────────────────────────────────────
EVAL_DIR    = os.path.dirname(os.path.abspath(__file__))   # evaluation/
PROJECT_ROOT = os.path.dirname(EVAL_DIR)                   # /app (in container)
NEURON_DIR  = os.path.join(PROJECT_ROOT, "NeuronModule")

# 加入 NeuronModule 讓 Python 找得到 .so
sys.path.insert(0, NEURON_DIR)

# ─── pyopencl GPU Preprocessor ───────────────────────────────────────────
try:
    import pyopencl as _cl
    _PYOCL = True
except ImportError:
    _PYOCL = False
    print("[Error] pyopencl not found. Please run `pip install pyopencl` first.")
    sys.exit(1)

# ── OpenCL Kernel: M2 (Branchless Sorting Network) ─────────────────────────
# [M2] Batcher's Odd-Even Mergesort (29 fixed comparators, no loops/branches)
#      replaces insertion sort, eliminates GPU SIMD branch-divergence stalls.
# NOTE: M1 Zero-Copy for input reverted (Mali cache coherency issues when
#       mapped buffer is written without unmap before kernel dispatch).
#       Input uses enqueue_copy (coherency-safe). Output uses mapped read buffer.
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

class GPUPreprocessor:
    """CPU pad/resize + GPU median/math (M1 Zero-Copy + M2 Branchless Sort)."""

    def __init__(self, track_size=10, imgsz=640):
        self.track_size = track_size
        self.imgsz = imgsz

        platforms = _cl.get_platforms()
        device = None
        for p in platforms:
            devs = p.get_devices(device_type=_cl.device_type.GPU)
            if devs:
                device = devs[0]
                break
        if device is None:
            raise RuntimeError("[OCL] No GPU device found")

        self._ocl_ctx   = _cl.Context([device])
        self._ocl_queue = _cl.CommandQueue(self._ocl_ctx)
        prog = _cl.Program(self._ocl_ctx, _OCL_SRC).build()
        self._ocl_k = prog.preprocess10

        # Input: standard device buffer + pre-allocated staging array
        mf = _cl.mem_flags
        n_in  = track_size * imgsz * imgsz          # uint8  bytes (4 MB)
        n_out = track_size * imgsz * imgsz * 4      # float32 bytes (16 MB)
        self._ocl_in_buf   = _cl.Buffer(self._ocl_ctx,
                                         mf.READ_ONLY,
                                         size=n_in)
        self._ocl_in_stage = np.empty((track_size, imgsz, imgsz), dtype=np.uint8)
        # Output: ALLOC_HOST_PTR + mapped once (GPU writes, CPU reads safely)
        self._ocl_out_buf  = _cl.Buffer(self._ocl_ctx,
                                         mf.WRITE_ONLY | mf.ALLOC_HOST_PTR,
                                         size=n_out)
        self._ocl_out_map, _ev = _cl.enqueue_map_buffer(
            self._ocl_queue, self._ocl_out_buf,
            _cl.map_flags.READ,
            0, (track_size, imgsz, imgsz), np.float32,
            is_blocking=True)

        # Warmup: trigger JIT compilation
        _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)
        self._ocl_k(self._ocl_queue, (imgsz, imgsz), None,
                    self._ocl_in_buf, self._ocl_out_buf,
                    np.int32(track_size), np.int32(imgsz), np.int32(imgsz))
        self._ocl_queue.finish()
        print(f"[OCL] GPU Preprocessor (M2 Branchless Sort) ready on: {device.name}")
        print(f"[OCL] Input enqueue_copy ({n_in//1024//1024}MB), "
              f"output mapped ({n_out//1024//1024}MB float32)")

    def preprocess_batch(self, frames_bgr):
        """CPU pad/resize → GPU branchless median+math.

        Input frames written into staging array, pushed via enqueue_copy
        (cache-coherent). Output read from mapped ALLOC_HOST_PTR buffer.
        Returns (input_np, orig_h, orig_w),
          input_np: shape (1, 10, 640, 640) float32, contiguous
        """
        orig_h, orig_w = frames_bgr[0].shape[:2]

        # Write each frame into staging buffer
        for i, frame_bgr in enumerate(frames_bgr):
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            sq = max(h, w)
            padded = np.zeros((sq, sq), dtype=np.uint8)
            padded[:h, :w] = gray
            self._ocl_in_stage[i] = cv2.resize(padded, (self.imgsz, self.imgsz),
                                                interpolation=cv2.INTER_LINEAR)

        # enqueue_copy guarantees GPU cache coherency
        _cl.enqueue_copy(self._ocl_queue, self._ocl_in_buf, self._ocl_in_stage)

        # Single kernel dispatch (M2 branchless sort + median + math)
        self._ocl_k(self._ocl_queue, (self.imgsz, self.imgsz), None,
                    self._ocl_in_buf, self._ocl_out_buf,
                    np.int32(self.track_size), np.int32(self.imgsz), np.int32(self.imgsz))
        self._ocl_queue.finish()

        # Read from mapped output buffer
        return self._ocl_out_map[np.newaxis].copy(), orig_h, orig_w


# ─── NMS（NumPy 版，與 ImageBufferPredictor_v2._postprocess 完全一致） ─
def non_max_suppression_np(pred_conf, pred_x, pred_y,
                            conf_threshold=0.5, dis_tolerance=20, stride=8):
    mask = pred_conf >= conf_threshold
    y_coords, x_coords = np.where(mask)
    if len(y_coords) == 0:
        return []

    conf_values = pred_conf[y_coords, x_coords]
    sorted_indices = np.argsort(-conf_values)
    sorted_conf = conf_values[sorted_indices]
    sorted_y = y_coords[sorted_indices]
    sorted_x = x_coords[sorted_indices]

    center = stride / 2.0
    px_0 = pred_x[sorted_y, sorted_x, 0]
    px_1 = pred_x[sorted_y, sorted_x, 1]
    py_0 = pred_y[sorted_y, sorted_x, 0]
    py_1 = pred_y[sorted_y, sorted_x, 1]

    xs1 = center * stride - px_0 + px_1
    ys1 = center * stride - py_0 + py_1
    current_xs = sorted_x * stride + xs1
    current_ys = sorted_y * stride + ys1

    keep = []
    result = []
    for i in range(len(sorted_conf)):
        cx, cy, conf = current_xs[i], current_ys[i], sorted_conf[i].item()
        is_far = True
        if keep:
            keep_arr = np.array(keep)
            dists_sq = (keep_arr[:, 0] - cx) ** 2 + (keep_arr[:, 1] - cy) ** 2
            if np.any(dists_sq < dis_tolerance ** 2):
                is_far = False
        if is_far:
            keep.append((cx, cy, conf))
            result.append((sorted_x[i], sorted_y[i], conf))
    return result

# ─── 後處理（與 ImageBufferPredictor_v2._postprocess 完全一致） ────────
def postprocess_dla(output_np, orig_h, orig_w,
                    conf_threshold=0.5, use_nms=True,
                    nc=1, feat_no=8, cell_num=80, stride=8):
    """
    output_np: raw float32 array from DLA (neuron_sdk_wrapper_v2 output bytes → view as float32)
    回傳 list of (frame_idx, x_orig, y_orig, conf)
    """
    feats = output_np.reshape(feat_no + nc, -1)   # (9, 64000)

    pred_distri = feats[:feat_no, :]               # (8, 64000)
    pred_probs  = feats[feat_no:, :]               # (1, 64000)

    pred_probs = pred_probs.T                      # (64000, 1)
    pred_pos   = pred_distri.T                     # (64000, 8)

    each_probs = pred_probs.reshape(10, cell_num, cell_num)
    each_pos   = pred_pos.reshape(10, cell_num, cell_num, feat_no)
    each_pos_x  = each_pos[..., :2]
    each_pos_y  = each_pos[..., 2:4]

    size  = max(orig_w, orig_h)
    scale = size / 640.0
    center = 0.5

    results = []
    for fi in range(10):
        p_conf   = each_probs[fi]
        p_cell_x = each_pos_x[fi]
        p_cell_y = each_pos_y[fi]

        if use_nms:
            nms_preds = non_max_suppression_np(
                p_conf, p_cell_x, p_cell_y,
                conf_threshold=conf_threshold,
                dis_tolerance=20, stride=stride)

            for (max_x, max_y, conf) in nms_preds:
                pred_x = max_x * stride + (center * stride
                                           - p_cell_x[int(max_y)][int(max_x)][0]
                                           + p_cell_x[int(max_y)][int(max_x)][1])
                pred_y = max_y * stride + (center * stride
                                           - p_cell_y[int(max_y)][int(max_x)][0]
                                           + p_cell_y[int(max_y)][int(max_x)][1])
                x_orig = float(min(max(pred_x * scale, 0), orig_w - 1))
                y_orig = float(min(max(pred_y * scale, 0), orig_h - 1))
                results.append((fi, x_orig, y_orig, conf))
        else:
            p_conf_masked = p_conf * (p_conf >= conf_threshold).astype(np.float32)
            max_pos = np.argmax(p_conf_masked)
            max_y_i, max_x_i = np.unravel_index(max_pos, p_conf.shape)
            max_conf = p_conf[max_y_i, max_x_i].item()
            if max_conf < conf_threshold:
                continue
            pred_x = max_x_i * stride + (center * stride
                                          - p_cell_x[max_y_i][max_x_i][0]
                                          + p_cell_x[max_y_i][max_x_i][1])
            pred_y = max_y_i * stride + (center * stride
                                          - p_cell_y[max_y_i][max_x_i][0]
                                          + p_cell_y[max_y_i][max_x_i][1])
            x_orig = float(min(max(pred_x * scale, 0), orig_w - 1))
            y_orig = float(min(max(pred_y * scale, 0), orig_h - 1))
            results.append((fi, x_orig, y_orig, max_conf))

    return results


# ─── 評估指標（與 benchmark_PyTorch_Acc 完全一致） ───────────────────
class Metrics:
    def __init__(self, tolerance: float):
        self.tolerance = tolerance
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, gt_row, pred_list):
        """
        幀級 (frame-level) 指標更新：每幀恰好貢獻 1 到 TP/FP/TN/FN。
        - TP: gt=有球, 預測在 tolerance 內
        - FN: gt=有球, 未偵測到或偵測偏離 (不論預測點數量)
        - TN: gt=無球, 無預測
        - FP: gt=無球, 有預測 (不論預測點數量，固定 +1)
        """
        gt_vis = int(gt_row['Visibility']) if gt_row is not None else 0

        if gt_vis == 1:
            gt_x, gt_y = float(gt_row['X']), float(gt_row['Y'])
            if len(pred_list) == 0:
                self.fn += 1
            else:
                best_dist = min(
                    math.sqrt((x - gt_x) ** 2 + (y - gt_y) ** 2)
                    for x, y, _ in pred_list
                )
                if best_dist <= self.tolerance:
                    self.tp += 1
                else:
                    self.fn += 1   # 偵測偏離 → 僅 FN，不額外計 FP
        else:
            if len(pred_list) == 0:
                self.tn += 1
            else:
                self.fp += 1      # 背景幀有預測 → 固定 +1（幀級）

    def summary(self) -> dict:
        total = self.tp + self.fp + self.fn + self.tn
        acc  = (self.tp + self.tn) / total if total > 0 else 0
        prec = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0
        rec  = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        return {
            'TP': self.tp, 'FP': self.fp, 'FN': self.fn, 'TN': self.tn,
            'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1,
        }


# ─── DLA 單一影片 Benchmark ────────────────────────────────────────────
def benchmark_video_dla(model, preprocessor: GPUPreprocessor, video_path, gt_csv_path,
                        metrics: Metrics,
                        conf_threshold=0.5, use_nms=True,
                        imgsz=640, track_size=10, nb_threads=2,
                        desc=''):
    """
    使用 NeuronInference (V2 SDK) 對單一影片做推論並累計 Metrics。
    推論流程:
      1. 每 10 幀做一次前處理 (使用 GPUPreprocessor) → input_np (1,10,640,640) float32
      2. 使用 enqueue / get_results 非同步推論
      3. NumPy 後處理 → 與 GT 比對
    """
    if not os.path.isfile(gt_csv_path):
        print(f"  [SKIP] GT CSV 不存在: {gt_csv_path}")
        return
    if not os.path.isfile(video_path):
        print(f"  [SKIP] 影片不存在: {video_path}")
        return

    gt_df = pd.read_csv(gt_csv_path).set_index('Frame')

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [SKIP] 無法開啟影片: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    num_batches  = total_frames // track_size

    # ── 非同步推論: enqueue + fetcher thread ────────────────────────
    # pending_meta[req_id] = (batch_frame_ids, orig_h, orig_w)
    pending_meta = {}
    result_list  = []   # (req_id, output_np, meta)
    result_lock  = threading.Lock()
    fetch_done   = threading.Event()
    total_enqueued = [0]

    def fetcher():
        received = 0
        eos_seen = False
        while True:
            req_id, outputs = model.get_results()
            if req_id == -1:
                eos_seen = True
                if received >= total_enqueued[0]:
                    break
                continue
            meta = pending_meta.pop(req_id, None)
            if meta is not None:
                # outputs[2] 為第 3 個 output buffer (raw bytes)，view 成 float32
                output_np = outputs[2].view(np.float32).copy()
                with result_lock:
                    result_list.append((req_id, output_np, meta))
            received += 1
            if eos_seen and received >= total_enqueued[0]:
                break
        fetch_done.set()

    fetch_t = threading.Thread(target=fetcher, daemon=True)
    fetch_t.start()

    pbar = tqdm(total=num_batches, desc=desc, leave=False)

    # ── 逐批 enqueue ────────────────────────────────────────────────
    for batch_i in range(num_batches):
        frames_bgr = []
        frame_ids  = []
        for fi in range(track_size):
            ret, frame = cap.read()
            if not ret:
                break
            frames_bgr.append(frame)
            frame_ids.append(batch_i * track_size + fi)

        if len(frames_bgr) < track_size:
            break

        input_np, orig_h, orig_w = preprocessor.preprocess_batch(frames_bgr)
        req_id = batch_i
        pending_meta[req_id] = (frame_ids, orig_h, orig_w)
        model.enqueue(input_np, req_id)
        total_enqueued[0] += 1
        pbar.update(1)

    cap.release()
    pbar.close()

    # 傳送 EOS 信號
    model.enqueue(np.zeros(0, dtype=np.uint8), -1)

    # 等待 fetcher 完成
    fetch_done.wait(timeout=120)
    fetch_t.join(timeout=5)

    # ── 後處理並計算 Metrics ─────────────────────────────────────────
    with result_lock:
        collected = list(result_list)

    for (req_id, output_np, meta) in collected:
        frame_ids, orig_h, orig_w = meta
        frame_results = postprocess_dla(
            output_np, orig_h, orig_w,
            conf_threshold=conf_threshold, use_nms=use_nms)

        pred_by_fi = {fi: [] for fi in range(track_size)}
        for (fi, x, y, conf) in frame_results:
            pred_by_fi[fi].append((x, y, conf))

        for fi in range(track_size):
            fid = frame_ids[fi]
            gt_row = gt_df.loc[fid] if fid in gt_df.index else None
            metrics.update(gt_row, pred_by_fi[fi])

    # ── 尾幀處理 (tail frames)：不足一批的幀，依 GT 計 FN/TN ──────────
    # 不做模型推論，一律視為「無預測」，確保 TP+FP+TN+FN = 影片總幀數
    tail_start = num_batches * track_size
    for fid in range(tail_start, total_frames):
        gt_row = gt_df.loc[fid] if fid in gt_df.index else None
        metrics.update(gt_row, [])  # pred_list 空 → FN(有球) 或 TN(無球)


# ─── 主程式 ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Tracknet1000 DLA Accuracy Benchmark (Neuron SDK V2) with GPU Preprocess')
    parser.add_argument('--dataset_dir', default='dataset',
                        help='dataset 根目錄 (相對於 PROJECT_ROOT，default: dataset)')
    parser.add_argument('--match', default=None,
                        help='指定單一 match，e.g. profession_match_10_test；不指定則跑全部')
    parser.add_argument('--weight',
                        default='LayerSensing/TrackNet/Tracknet1000/weights/best_core1_relax_opt3.dla',
                        help='DLA 檔案路徑（相對於 PROJECT_ROOT）')
    parser.add_argument('--nb_threads', type=int, default=2,
                        help='NeuronInference 執行緒數 (default: 2)')
    parser.add_argument('--tolerance', type=float, default=12.5,
                        help='判定正確的像素容忍距離 (default: 12.5)')
    parser.add_argument('--conf_threshold', type=float, default=0.5,
                        help='confidence threshold (default: 0.5)')
    parser.add_argument('--no_nms', action='store_true',
                        help='停用 NMS，只取最高 conf 的點')
    parser.add_argument('--save_csv', type=str, default=None,
                        help='將詳細結果儲存為 CSV 路徑 (e.g. dla_results.csv)')
    args = parser.parse_args()

    use_nms = not args.no_nms

    # ── 載入 DLA 模型 ──────────────────────────────────────────────
    from neuron_sdk_wrapper_v2 import NeuronInference

    weight_path = os.path.join(PROJECT_ROOT, args.weight)
    if not os.path.isfile(weight_path):
        print(f"[Error] DLA 檔案不存在: {weight_path}")
        sys.exit(1)

    print(f"[Benchmark] 載入 DLA 模型: {weight_path}")
    print(f"[Benchmark] NeuronInference nbThreads={args.nb_threads}")
    model = NeuronInference(weight_path, nbThreads=args.nb_threads, backlog=2048)
    print("[Benchmark] 模型載入完成")

    # ── 建立 GPU Preprocessor ────────────────────────────────────────
    preprocessor = GPUPreprocessor(track_size=10, imgsz=640)

    # ── 找出 match 資料夾 ─────────────────────────────────────────
    dataset_root = os.path.join(PROJECT_ROOT, args.dataset_dir)
    if args.match:
        match_dirs = [os.path.join(dataset_root, args.match)]
    else:
        match_dirs = sorted(glob(os.path.join(dataset_root, '*_test')))

    if not match_dirs:
        print(f"[Error] 找不到任何 match 資料夾於: {dataset_root}")
        sys.exit(1)

    print(f"[Benchmark] DLA={os.path.basename(weight_path)}, "
          f"共 {len(match_dirs)} 個 match, tolerance={args.tolerance} px\n")

    global_metrics = Metrics(tolerance=args.tolerance)
    csv_rows = []

    for match_dir in match_dirs:
        match_name = os.path.basename(match_dir)
        video_root = os.path.join(match_dir, 'video')
        gt_root    = os.path.join(match_dir, 'static_removal_after_csv')

        if not os.path.isdir(video_root):
            print(f"[SKIP] 找不到 video 資料夾: {video_root}")
            continue

        match_metrics = Metrics(tolerance=args.tolerance)

        video_files = sorted(glob(os.path.join(video_root, '*.mp4')))
        for video_path in video_files:
            video_name  = os.path.splitext(os.path.basename(video_path))[0]
            gt_csv_path = os.path.join(gt_root, f"{video_name}_ball.csv")

            video_metrics = Metrics(tolerance=args.tolerance)
            benchmark_video_dla(
                model=model,
                preprocessor=preprocessor,
                video_path=video_path,
                gt_csv_path=gt_csv_path,
                metrics=video_metrics,
                conf_threshold=args.conf_threshold,
                use_nms=use_nms,
                nb_threads=args.nb_threads,
                desc=f"{match_name}/{video_name}",
            )

            vr = video_metrics.summary()
            print(f"  └─ [{video_name}] "
                  f"Acc={vr['Accuracy']:.3f} | Prec={vr['Precision']:.3f} | "
                  f"Rec={vr['Recall']:.3f} | F1={vr['F1']:.3f} "
                  f"(TP={vr['TP']}, FP={vr['FP']}, FN={vr['FN']}, TN={vr['TN']})")

            experiment_id = (f"{match_name}_static_removal_after_csv"
                             f"_{video_name}_ball_DLA_GPU_Preprocess")
            csv_rows.append({
                'experiment_id':  experiment_id,
                'dla_file':       os.path.basename(weight_path),
                'threshold_px':   args.tolerance,
                'TP':             vr['TP'],
                'FP':             vr['FP'],
                'FN':             vr['FN'],
                'TN':             vr['TN'],
                'Accuracy':       vr['Accuracy'],
                'Recall':         vr['Recall'],
                'Precision':      vr['Precision'],
                'F1_score':       vr['F1'],
            })

            match_metrics.tp += video_metrics.tp
            match_metrics.fp += video_metrics.fp
            match_metrics.fn += video_metrics.fn
            match_metrics.tn += video_metrics.tn

        r = match_metrics.summary()
        print(f"▶ [{match_name}] MATCH TOTAL: "
              f"Acc={r['Accuracy']:.3f} | Prec={r['Precision']:.3f} | "
              f"Rec={r['Recall']:.3f} | F1={r['F1']:.3f} "
              f"(TP={r['TP']}, FP={r['FP']}, FN={r['FN']}, TN={r['TN']})\n")

        global_metrics.tp += match_metrics.tp
        global_metrics.fp += match_metrics.fp
        global_metrics.fn += match_metrics.fn
        global_metrics.tn += match_metrics.tn

    # ── 全域結果 ───────────────────────────────────────────────────
    g = global_metrics.summary()
    print("\n" + "=" * 60)
    print(f"[OVERALL]  DLA={os.path.basename(weight_path)}, tolerance={args.tolerance} px")
    print(f"  Accuracy  : {g['Accuracy']:.4f}  ({g['Accuracy']*100:.2f}%)")
    print(f"  Precision : {g['Precision']:.4f}  ({g['Precision']*100:.2f}%)")
    print(f"  Recall    : {g['Recall']:.4f}  ({g['Recall']*100:.2f}%)")
    print(f"  F1-Score  : {g['F1']:.4f}  ({g['F1']*100:.2f}%)")
    print(f"  TP={g['TP']}  FP={g['FP']}  FN={g['FN']}  TN={g['TN']}")
    print("=" * 60)

    # ── 寫入 CSV ───────────────────────────────────────────────────
    if args.save_csv and csv_rows:
        df_out = pd.DataFrame(csv_rows)
        cols = ['experiment_id', 'dla_file', 'threshold_px',
                'TP', 'FP', 'FN', 'TN',
                'Accuracy', 'Recall', 'Precision', 'F1_score']
        df_out = df_out[cols]
        out_path = os.path.abspath(args.save_csv)
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        df_out.to_csv(out_path, index=False)
        print(f"\n[CSV] 結果已儲存至: {out_path}")

    del model


if __name__ == '__main__':
    main()
