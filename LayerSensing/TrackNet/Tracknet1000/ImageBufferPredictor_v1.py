import sys
import json
from pathlib import Path
import threading
import time
import queue
from typing import Tuple, List
import logging # [新增] 確保 LOGGER 正常運作

import cv2
import numpy as np
import torch
from lib.point import Point
import paho.mqtt.client as mqtt
from LayerCamera.CameraSystemC.recorder_module import ImageBuffer

# [修改] 引入 Neuron SDK
from NeuronModule.neuron_sdk_wrapper import NeuronInference
import os
DIRNAME = os.path.dirname(os.path.abspath(__file__))
ROOTDIR = os.path.dirname(DIRNAME)
LOGGER = logging.getLogger(__name__)
try:
    from numba import njit, prange
except ImportError:
    print("Error: Could not import 'numba'. Please install numba for fast median.")
    sys.exit(1)

@njit(fastmath=True, nogil=True)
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
                 path: str = None, save_pred_images: bool = False, use_nms: bool = True):

        self.save_dir = path
        
        cv2.ocl.setUseOpenCL(True)
        LOGGER.info(f'[Predictor] OpenCV OpenCL enabled: {cv2.ocl.useOpenCL()}')
        
        # [修改] 初始化 Neuron Model 取代 AutoBackend

        LOGGER.info(f'[Predictor] Loading Neuron Model: {weight}')
        try:
            self.model = NeuronInference(weight)
        except Exception as e:
            LOGGER.info(f'[Predictor] Loading Neuron Model Failed...')
            sys.exit(1)

        self.output_width = output_width
        self.output_height = output_height
        LOGGER.info(f'[Predictor] Output size: {self.output_width}x{self.output_height}')
        print("Output size")

        self.mqttc = mqttc
        self.data_handler = data_handler
        self.image_buffer = image_buffer
        self.track_size = 10
        self.imgsz = 640

        self.save_pred_images = save_pred_images
        self.use_nms = use_nms
        self._frame_cache = {}

        # [修改] 移除複雜的 GPU Streams 與 Event Pool，使用單純的 Queuezzz
        self.infer_q = queue.Queue(maxsize=512)
        self.result_q = queue.Queue(maxsize=512)
        self._stopper = threading.Event()
        

    def start(self):
        print("[Predictor] Start")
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
        print("[Predictor] All threads finished.")

    def stop(self):
        self.running = False

    def _preprocess_loop(self):
        # Warmup Numba JIT
        try:
            dummy_concat = np.zeros((self.track_size, self.imgsz, self.imgsz), dtype=np.uint8)
            fast_median_10(dummy_concat)
        except Exception as e:
            LOGGER.warning(f"Fast median JIT warmup error: {e}")

        count = 0
        last_time = time.time()
        
        acc_wait = 0.0
        acc_pad = 0.0
        acc_stack = 0.0
        acc_median = 0.0
        acc_math = 0.0

        while self.running:
            try:
                t0 = time.time()
                input_np, fids, timestamps, timing = self._preprocess()
                t1 = time.time()
                
                acc_wait += timing['wait_only']
                acc_pad += timing['pad_only']
                acc_stack += timing['stack']
                acc_median += timing['median']
                acc_math += timing['math']
                
                count += 1
                if count % 10 == 0:
                    try:
                        buf_sz = self.image_buffer.size
                        buf_max = self.image_buffer.max_size
                        infer_frames = self.infer_q.qsize() * self.track_size
                        result_frames = self.result_q.qsize() * self.track_size
                        LOGGER.info(f"[QueueStatus] ImageBuffer: {buf_sz}/{buf_max} | InferQ: {infer_frames} | ResultQ: {result_frames}")
                    except Exception:
                        pass
                    curr_time = time.time()
                    
                    avg_wait = (acc_wait / 10) * 1000
                    avg_pad = (acc_pad / 10) * 1000
                    avg_stack = (acc_stack / 10) * 1000
                    avg_median = (acc_median / 10) * 1000
                    avg_math = (acc_math / 10) * 1000
                    
                    LOGGER.info(f"[Profiler] Pre-process took {(avg_pad+avg_stack+avg_median+avg_math):.2f} ms")
                    # LOGGER.info(f"   -> Wait IO: {avg_wait:.2f} ms")
                    LOGGER.info(f"   -> Resize/Pad: {avg_pad:.2f} ms")
                    LOGGER.info(f"   -> Stack: {avg_stack:.2f} ms")
                    LOGGER.info(f"   -> Numba Median: {avg_median:.2f} ms")
                    LOGGER.info(f"   -> Math/Norm: {avg_math:.2f} ms")
                    
                    acc_wait = 0.0
                    acc_pad = 0.0
                    acc_stack = 0.0
                    acc_median = 0.0
                    acc_math = 0.0
                    last_time = curr_time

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
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = self.pad_to_square(img)
            img = cv2.resize(img, dsize=(self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            
            frames.append(img.astype(np.uint8))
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
        
        t_median_s = time.time()
        median_val = fast_median_10(img_concat)
        t_median_e = time.time()
        timing['median'] = t_median_e - t_median_s
        
        t_math_s = time.time()
        input_data = np.empty((1, self.track_size, self.imgsz, self.imgsz), dtype=np.float32)
        for i in range(self.track_size):
            diff = cv2.subtract(frames[i], median_val)
            np.multiply(diff, 1.0/255.0, out=input_data[0, i], dtype=np.float32)
            
        input_data = np.ascontiguousarray(input_data)
        t_math_e = time.time()
        timing['math'] = t_math_e - t_math_s
        
        return input_data, fids, timestamps, timing

    def _inference_loop(self):
        count = 0
        last_time = time.time()
        while self.running:
            try:
                item = self.infer_q.get()
                if item is None:
                    self.result_q.put(None)
                    break

                input_np, meta = item

                t0 = time.time()
                self.model.load_data(input_np)
                self.model.inference()
                raw_outputs = self.model.get_results()
                
                output_np = raw_outputs[2].view(np.float32)
                t1 = time.time()
                
                count += 1
                if count % 10 == 0:
                    LOGGER.info(f"[Profiler] Inference took {(t1 - t0)*1000:.2f} ms")

                try:
                    # 將 numpy 結果放入 result_q
                    self.result_q.put_nowait((output_np, meta))
                except queue.Full:
                    LOGGER.warning("[Predictor] result_q 已滿，無法放入新資料")
            except Exception as e:
                LOGGER.warning(f"Inference loop error: {e}")

    def _postprocess_loop(self):
        frames_since_report = 0
        last_time = time.time()
        while self.running:
            try:
                item = self.result_q.get()
                if item is None:
                    break
                    
                output_np, meta = item

                t0 = time.time()
                self._postprocess(output_np, meta)
                t1 = time.time()
                
                frames_since_report += self.track_size
                curr_time = time.time()
                elapsed = curr_time - last_time
                
                if elapsed >= 1.0:
                    system_fps = frames_since_report / elapsed
                    LOGGER.info("==================================================")
                    LOGGER.info(f"[System FPS] True Pipeline Output: {system_fps:.2f} frames/sec")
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