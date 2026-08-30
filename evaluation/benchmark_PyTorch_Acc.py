"""
Tracknet1000 獨立 Benchmark 腳本 (從影片讀取版本)

直接讀取 dataset/profession_match_{n}_test/video/{video_name}.mp4
對應 Ground Truth: dataset/profession_match_{n}_test/static_removal_after_csv/{video_name}_ball.csv
計算 Accuracy, Precision, Recall, F1，並可匯出結果 CSV

使用方式:
    python benchmark_from_video.py
    python benchmark_from_video.py --match profession_match_10_test --tolerance 12.5
    python benchmark_from_video.py --save_csv my_report.csv
"""

import argparse
import math
import os
import sys
from glob import glob

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# ─── 把專案根目錄加入 Python 路徑 ──────────────────────────────────────
ROOTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOTDIR)

from ultralytics.nn.autobackend import AutoBackend
from ultralytics.yolo.cfg import get_cfg
from ultralytics.yolo.utils import DEFAULT_CFG
from ultralytics.yolo.utils.torch_utils import select_device


# ─── NMS（與 ImageBufferPredictor.py 完全一致） ───────────────────────
def non_max_suppression(pred_conf, pred_x, pred_y,
                        conf_threshold=0.5, dis_tolerance=20, stride=8):
    mask = pred_conf >= conf_threshold
    conf_values = pred_conf[mask]
    indices = torch.nonzero(mask)
    if len(conf_values) == 0:
        return []

    sorted_indices = torch.argsort(conf_values, descending=True)
    sorted_conf_values = conf_values[sorted_indices]
    sorted_positions = indices[sorted_indices]

    keep, result = [], []
    center = stride / 2
    for i in range(len(sorted_conf_values)):
        yc, xc = sorted_positions[i].tolist()
        x1 = center * stride - pred_x[yc][xc][0] + pred_x[yc][xc][1]
        y1 = center * stride - pred_y[yc][xc][0] + pred_y[yc][xc][1]
        conf = sorted_conf_values[i].item()
        cur_x = xc * stride + x1
        cur_y = yc * stride + y1

        far = True
        for x2, y2, _ in keep:
            if torch.sqrt((cur_x - x2) ** 2 + (cur_y - y2) ** 2) < dis_tolerance:
                far = False
                break
        if far:
            keep.append((cur_x, cur_y, conf))
            result.append((xc, yc, conf))
    return result


# ─── 前處理：pad 到正方形 ─────────────────────────────────────────────
def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    size = max(h, w)
    padded = np.zeros((size, size), dtype=img.dtype)
    padded[:h, :w] = img
    return padded


# ─── 後處理（與 ImageBufferPredictor._postprocess 完全一致） ───────────
def postprocess(output_tensor, orig_h, orig_w,
                conf_threshold=0.5, use_nms=True,
                nc=1, feat_no=8, cell_num=80, stride=8):
    """
    回傳 list of (frame_idx_in_batch, pred_x_orig, pred_y_orig, conf)
    """
    feats = output_tensor[0][0]
    pred_distri, pred_probs = feats.view(feat_no + nc, -1).split((feat_no, nc), 0)
    pred_probs = pred_probs.permute(1, 0)
    pred_pos   = pred_distri.permute(1, 0)

    each_probs = pred_probs.view(10, cell_num, cell_num)
    each_pos   = pred_pos.view(10, cell_num, cell_num, feat_no)
    each_pos_x = each_pos[..., :2]
    each_pos_y = each_pos[..., 2:4]

    size  = max(orig_w, orig_h)
    scale = size / 640.0
    center = 0.5

    results = []
    for fi in range(10):
        p_conf   = each_probs[fi]
        p_cell_x = each_pos_x[fi]
        p_cell_y = each_pos_y[fi]

        if use_nms:
            preds = non_max_suppression(p_conf, p_cell_x, p_cell_y,
                                        conf_threshold=conf_threshold,
                                        dis_tolerance=20, stride=stride)
            for (gx, gy, conf) in preds:
                px = gx * stride + (center * stride - p_cell_x[int(gy)][int(gx)][0]
                                    + p_cell_x[int(gy)][int(gx)][1])
                py = gy * stride + (center * stride - p_cell_y[int(gy)][int(gx)][0]
                                    + p_cell_y[int(gy)][int(gx)][1])
                x_orig = float(min(max(px.item() * scale, 0), orig_w - 1))
                y_orig = float(min(max(py.item() * scale, 0), orig_h - 1))
                results.append((fi, x_orig, y_orig, conf))
        else:
            p_conf_masked = p_conf * (p_conf >= conf_threshold).float()
            max_pos = torch.argmax(p_conf_masked)
            my, mx = np.unravel_index(max_pos.cpu().numpy(), p_conf.shape)
            max_conf = p_conf[my, mx].item()
            if max_conf < conf_threshold:
                continue
            px = mx * stride + (center * stride - p_cell_x[my][mx][0]
                                 + p_cell_x[my][mx][1])
            py = my * stride + (center * stride - p_cell_y[my][mx][0]
                                 + p_cell_y[my][mx][1])
            x_orig = float(min(max(px.item() * scale, 0), orig_w - 1))
            y_orig = float(min(max(py.item() * scale, 0), orig_h - 1))
            results.append((fi, x_orig, y_orig, max_conf))

    return results


# ─── 評估指標 ─────────────────────────────────────────────────────────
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


# ─── 從影片推論並計算指標 ─────────────────────────────────────────────
def benchmark_video_from_mp4(model, device, fp16,
                              video_path: str, gt_csv_path: str,
                              metrics: Metrics,
                              conf_threshold: float = 0.5,
                              use_nms: bool = True,
                              imgsz: int = 640,
                              track_size: int = 10,
                              desc: str = ''):
    if not os.path.isfile(gt_csv_path):
        print(f"  [SKIP] GT CSV 不存在: {gt_csv_path}")
        return
    if not os.path.isfile(video_path):
        print(f"  [SKIP] 影片不存在: {video_path}")
        return

    # 讀取 Ground Truth
    gt_df = pd.read_csv(gt_csv_path).set_index('Frame')

    # 開啟影片
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [SKIP] 無法開啟影片: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 以 track_size 為一批，不重疊地取幀
    num_batches = total_frames // track_size

    pbar = tqdm(total=num_batches, desc=desc, leave=False)

    for batch_i in range(num_batches):
        raw_frames = []
        batch_frame_ids = []

        for fi in range(track_size):
            ret, frame_bgr = cap.read()
            if not ret:
                break
            frame_id = batch_i * track_size + fi
            batch_frame_ids.append(frame_id)

            # 灰階 → pad → resize（與 ImageBufferPredictor 完全一致）
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            sq   = pad_to_square(gray)
            rs   = cv2.resize(sq, (imgsz, imgsz), interpolation=cv2.INTER_CUBIC)
            raw_frames.append(np.expand_dims(rs, 0))  # (1, H, W)

        if len(raw_frames) < track_size:
            break  # 最後一批不足 10 幀，跳過

        # 組成 tensor，GPU 上做 median subtraction（與 _inference_loop 完全一致）
        tensor = torch.from_numpy(np.concatenate(raw_frames, 0)).contiguous()

        with torch.no_grad():
            inp = tensor.to(device, non_blocking=True)  # (10, 640, 640)
            median = inp.median(dim=0).values
            inp.sub_(median).clamp_(0, 255).div_(255.0)
            inp = inp.unsqueeze(0)                       # (1, 10, 640, 640)
            if fp16:
                inp = inp.half()
            output = model(inp)

        # 後處理
        frame_results = postprocess(output, orig_h, orig_w,
                                    conf_threshold=conf_threshold,
                                    use_nms=use_nms)

        # 整理每幀的預測點
        pred_by_fi = {fi: [] for fi in range(track_size)}
        for (fi, x, y, conf) in frame_results:
            pred_by_fi[fi].append((x, y, conf))

        # 與 GT 比較
        for fi in range(track_size):
            fid = batch_frame_ids[fi]
            gt_row = gt_df.loc[fid] if fid in gt_df.index else None
            metrics.update(gt_row, pred_by_fi[fi])

        pbar.update(1)

    pbar.close()

    # ── 尾幀處理 (tail frames)：不足一批的幀，依 GT 計 FN/TN ──────────
    # 不做模型推論，一律視為「無預測」，確保 TP+FP+TN+FN = 影片總幀數
    tail_start = num_batches * track_size
    for fid in range(tail_start, total_frames):
        gt_row = gt_df.loc[fid] if fid in gt_df.index else None
        metrics.update(gt_row, [])  # pred_list 空 → FN(有球) 或 TN(無球)

    cap.release()


# ─── 主程式 ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Tracknet1000 Benchmark — 直接從影片讀取版')
    parser.add_argument('--dataset_dir', default='dataset',
                        help='dataset 根目錄 (default: dataset)')
    parser.add_argument('--match', default=None,
                        help='指定單一 match，例如 profession_match_10_test；'
                             '不指定則跑全部')
    parser.add_argument('--weight',
                        default='LayerSensing/TrackNet/Tracknet1000/weights/best.pt',
                        help='模型權重路徑')
    parser.add_argument('--tolerance', type=float, default=12.5,
                        help='判定正確的像素容忍距離 (default: 12.5)')
    parser.add_argument('--conf_threshold', type=float, default=0.5,
                        help='confidence threshold (default: 0.5)')
    parser.add_argument('--no_nms', action='store_true',
                        help='停用 NMS，只取最高 conf 的點')
    parser.add_argument('--device', default='',
                        help='cuda device, e.g. 0 or cpu (default: auto)')
    parser.add_argument('--save_csv', type=str, default=None,
                        help='將詳細結果儲存為 CSV 檔案的路徑 (e.g. results.csv)')
    args = parser.parse_args()

    use_nms = not args.no_nms

    # ── 載入模型 ──
    weight_path = os.path.join(ROOTDIR, args.weight)
    print(f"[Benchmark] 載入模型: {weight_path}")
    cfg = get_cfg(DEFAULT_CFG)
    device = select_device(args.device)
    model = AutoBackend(weight_path, device=device,
                        dnn=cfg.dnn, fp16=cfg.half, fuse=True, verbose=False)
    model.eval()
    fp16 = model.fp16
    print(f"[Benchmark] Device: {device}, FP16: {fp16}")

    # ── 找出要跑的 match 資料夾 ──
    dataset_root = os.path.join(ROOTDIR, args.dataset_dir)
    if args.match:
        match_dirs = [os.path.join(dataset_root, args.match)]
    else:
        match_dirs = sorted(glob(os.path.join(dataset_root, '*_test')))

    print(f"[Benchmark] 共 {len(match_dirs)} 個 match，"
          f"tolerance={args.tolerance} px，GT=static_removal_after_csv\n")

    global_metrics = Metrics(tolerance=args.tolerance)
    per_match_results = []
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
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            gt_csv_path = os.path.join(gt_root, f"{video_name}_ball.csv")

            video_metrics = Metrics(tolerance=args.tolerance)
            benchmark_video_from_mp4(
                model=model, device=device, fp16=fp16,
                video_path=video_path,
                gt_csv_path=gt_csv_path,
                metrics=video_metrics,
                conf_threshold=args.conf_threshold,
                use_nms=use_nms,
                desc=f"{match_name}/{video_name}"
            )

            vr = video_metrics.summary()
            print(f"  └─ [{video_name}] "
                  f"Acc={vr['Accuracy']:.3f} | Prec={vr['Precision']:.3f} | "
                  f"Rec={vr['Recall']:.3f} | F1={vr['F1']:.3f} "
                  f"(TP={vr['TP']}, FP={vr['FP']}, FN={vr['FN']}, TN={vr['TN']})")

            # 記錄 CSV row
            experiment_id = f"{match_name}_static_removal_after_csv_{video_name}_ball"
            csv_rows.append({
                'experiment_id':  experiment_id,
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

            # 累加到 match_metrics
            match_metrics.tp += video_metrics.tp
            match_metrics.fp += video_metrics.fp
            match_metrics.fn += video_metrics.fn
            match_metrics.tn += video_metrics.tn

        r = match_metrics.summary()
        per_match_results.append((match_name, r))
        print(f"▶ [{match_name}] MATCH TOTAL: "
              f"Acc={r['Accuracy']:.3f} | Prec={r['Precision']:.3f} | "
              f"Rec={r['Recall']:.3f} | F1={r['F1']:.3f} "
              f"(TP={r['TP']}, FP={r['FP']}, FN={r['FN']}, TN={r['TN']})\n")

        # 累加到 global_metrics（一整個 match 完畢後才累加一次）
        global_metrics.tp += match_metrics.tp
        global_metrics.fp += match_metrics.fp
        global_metrics.fn += match_metrics.fn
        global_metrics.tn += match_metrics.tn

    # ── 全域結果 ──
    g = global_metrics.summary()
    print("\n" + "=" * 60)
    print(f"[OVERALL]  tolerance={args.tolerance} px")
    print(f"  Accuracy  : {g['Accuracy']:.4f}  ({g['Accuracy']*100:.2f}%)")
    print(f"  Precision : {g['Precision']:.4f}  ({g['Precision']*100:.2f}%)")
    print(f"  Recall    : {g['Recall']:.4f}  ({g['Recall']*100:.2f}%)")
    print(f"  F1-Score  : {g['F1']:.4f}  ({g['F1']*100:.2f}%)")
    print(f"  TP={g['TP']}  FP={g['FP']}  FN={g['FN']}  TN={g['TN']}")
    print("=" * 60)

    # ── 寫入 CSV ──
    if args.save_csv and len(csv_rows) > 0:
        df_out = pd.DataFrame(csv_rows)
        cols = ['experiment_id', 'threshold_px', 'TP', 'FP', 'FN', 'TN',
                'Accuracy', 'Recall', 'Precision', 'F1_score']
        df_out = df_out[cols]
        out_path = os.path.abspath(args.save_csv)
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        df_out.to_csv(out_path, index=False)
        print(f"\n[CSV] 結果已成功儲存至: {out_path}")


if __name__ == '__main__':
    main()