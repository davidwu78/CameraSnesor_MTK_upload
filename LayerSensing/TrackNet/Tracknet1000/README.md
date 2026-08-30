## init
- 需手動下載 weight，檔案放在 140.113.213.131 `/home/nol/bartek/camerasensor/LayerSensing/TrackNet/Tracknet1000/weights/best.pt`
- 請將該檔案複製到專案中的 `LayerSensing/TrackNet/Tracknet1000/weights` 路徑中，檔名不需調整


## 檔案對應總覽

### Predict 系列（推論執行緒入口）

| 檔案 | 用途 | 使用 Predictor | 模型格式 |
|---|---|---|---|
| `Predict.py` | **V1**，Genio 板子端推論 | `ImageBufferPredictor` | `.mdla3.dla`（Neuron SDK V1） |
| `Predict_v2.py` | **V2**，Genio 板子端推論 | `ImageBufferPredictor_v2` | `.dla`（Neuron SDK V2） |
| `Predict_old.py` | **舊版（AI PC 端）**，使用 GPU 推論 | `ImageBufferPredictor`（old） | `.pt`（PyTorch / ultralytics） |

> `Predict.py` 與 `Predict_v2.py` 皆在 **Genio 700 (MT8390)** 板子上執行，差異在於底層 Neuron Runtime API 版本（V1 vs V2）。  
> `Predict_old.py` 為早期在 **AI PC（CUDA GPU）** 上執行的版本，透過 ultralytics 框架推論，目前已不使用。

---

### ImageBufferPredictor 系列（核心推論邏輯）

| 檔案 | 對應 API | 前處理加速 | 說明 |
|---|---|---|---|
| `ImageBufferPredictor.py` | Neuron SDK **V1**（`neuron_sdk_wrapper`） | Numba（CPU） | 同步推論，buffer pool 為單一固定 buffer |
| `ImageBufferPredictor_v2.py` | Neuron SDK **V2**（`neuron_sdk_wrapper_v2`） | Numba / **OpenCL（GPU）** 可選 | 非同步推論，preprocess_mode 可設為 `"gpu"` 啟用 OpenCL kernel |
| `ImageBufferPredictor_old.py` | **ultralytics（AI PC）** | PyTorch / CUDA | 舊版 AI PC 端，依賴 ultralytics `AutoBackend`，已不在板子上使用 |

#### V1 vs V2 主要差異

| 面向 | ImageBufferPredictor (V1) | ImageBufferPredictor_v2 (V2) |
|---|---|---|
| 底層 Neuron API | `NeuronRuntime_*`（同步） | `NeuronRuntimeV2_*`（非同步 Callback） |
| NeuronModule | `neuron_sdk_wrapper` | `neuron_sdk_wrapper_v2` |
| 前處理 | Numba njit（CPU） | Numba 或 OpenCL Branchless Sorting Network（GPU） |
| Buffer Pool | 單一固定 buffer | 多組 BufferSet（pool_size = nbThreads × 2） |
| `preprocess_mode` 參數 | 無 | `"cpu"` / `"gpu"` 可切換 |

---

### 其他檔案

| 檔案 | 說明 |
|---|---|
| `ImageBufferDataset.py` | 影像 buffer 轉 dataset 工具，供 Predictor 內部使用 |
| `InferenceWorker.py` | 推論 Worker 執行緒，管理 enqueue/dequeue 流程 |
| `neuron_wrapper.cpp` | 本目錄備份的 Neuron SDK V1 C++ Extension 原始碼 |
| `neuron_sdk_wrapper.*.so` | 已編譯的 V1 Python Extension |
| `weights/` | 模型權重目錄（需手動放置） |



## 模型轉換流程 (Model Transformation)

模型轉換流程分為兩個階段：先在 PC 端將 PyTorch 模型轉換為 TFLite 格式，再於 Genio 開發板上將 TFLite 編譯為 DLA 格式。

### 階段一：PC 端 (PyTorch -> ONNX -> TFLite)
請在 PC 端的 `CameraSensor` 環境下執行以下步驟。

**1. PyTorch (`.pt`) 轉 ONNX (`.onnx`)**
使用以下 Python 腳本將 YOLOv8 模型轉換為 ONNX 格式：

```python
import torch
import torch.nn as nn
from ultralytics import YOLO

class Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x):
        out = self.model(x)
        # 假設 out 是 (pred, aux)，那就拼起來或回傳 tuple
        print("out[0] =", out[0].shape)

        print("out[1] type =", type(out[1]))
        print("out[1] len =", len(out[1]))

        for i, t in enumerate(out[1]):
            print(f"out[1][{i}] =", t.shape)
            
        return out[0], out[1]

# 載入 YOLOv8 模型
base_model = YOLO("best.pt").model
model = Wrapper(base_model)
model.eval()

dummy_input = torch.randn(1, 10, 640, 640)

torch.onnx.export(
    model, 
    dummy_input, 
    "best.onnx", 
    input_names=["images"], 
    output_names=["pred", "aux"], 
    opset_version=12
)
```

**2. ONNX (`.onnx`) 轉 TensorFlow PB (`.pb`)**
使用 `onnx-tf` 進行轉換：
```bash
onnx-tf convert -i best.onnx -o best.pb
```

**3. TensorFlow PB (`.pb`) 轉 TFLite (`.tflite`)**
轉換為 FP32 的 TFLite 模型：
```bash
tflite_convert --saved_model_dir=best.pb --output_file=best.tflite
```

*(備註：關於 FP16 等量化操作，實務上不在轉 tflite 階段執行，而是後續交由 Neuron Compiler 處理。如果仍然需要 fp16 tflite 的話可參考下令：)*
```bash
tflite_convert \
  --saved_model_dir=best.pb \
  --output_file=best_fp16.tflite \
  --optimizations=OPTIMIZE_FOR_SIZE \
  --target_spec.supported_types=FLOAT16
```

---

### 階段二：Genio 板端 (TFLite -> DLA)
將產生的 `best.tflite` 移至 Genio 開發板上，並使用 Neuron Compiler 進行編譯：

```bash
ncc-tflite best.tflite --opt 3 --num-mdla 1 --relax-fp32 -d best.dla
```
