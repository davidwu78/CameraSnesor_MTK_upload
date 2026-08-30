# NeuronModule — Makefile 與 Wrapper 對應說明

本目錄包含針對 **Genio 700 (MT8390)** NPU 的 Python C++ Extension，
透過 [pybind11](https://github.com/pybind/pybind11) 將 MediaTek Neuron Runtime SDK 封裝成可供 Python 呼叫的推論介面。

---

## 總覽對應表

| Makefile | 原始碼 | 輸出 `.so` | API 版本 | Buffer Pool 策略 |
|---|---|---|---|---|
| `Makefile` | `neuron_wrapper.cpp` | `neuron_sdk_wrapper*.so` | **V1** | 單一固定 Buffer（同步） |
| `MakefileV2` | `neuron_wrapper_v2.cpp` | `neuron_sdk_wrapper_v2*.so` | **V2** | `pool_size = nbThreads × 2` |
| `MakefileV2_poolsize` | `neuron_wrapper_v2_2set.cpp` | `neuron_sdk_wrapper_v2_2set*.so` | **V2** | `pool_size = 2`（固定） |
| `MakefileV2_poolsize` | `neuron_wrapper_v2_nset.cpp` | `neuron_sdk_wrapper_v2_nset*.so` | **V2** | `pool_size = nbThreads` |
| `MakefileV2_poolsize` | `neuron_wrapper_v2_nplus1set.cpp` | `neuron_sdk_wrapper_v2_nplus1set*.so` | **V2** | `pool_size = nbThreads + 1` |

---

## API 版本差異

### V1 — `neuron_wrapper.cpp` / `Makefile`

- **Header**：`RuntimeAPI.h`（`/usr/include/neuron/api/`）
- **執行模式**：**同步**，每次 inference 會阻塞直到完成
- **核心 API**：

  ```cpp
  NeuronRuntime_create(&options, &runtime_)
  NeuronRuntime_loadNetworkFromFile(runtime_, path)
  NeuronRuntime_setInput(runtime_, idx, buf, size, attr)
  NeuronRuntime_setOutput(runtime_, idx, buf, size, attr)
  NeuronRuntime_inference(runtime_)
  NeuronRuntime_release(runtime_)
  ```

- **Python 介面**（模組名 `neuron_sdk_wrapper`）：

  | 方法 | 說明 |
  |---|---|
  | `__init__(dla_path)` | 載入模型並完成 warm-up |
  | `load_data(numpy_array)` | 複製輸入資料並綁定 I/O Buffer |
  | `inference()` | 同步執行推論（釋放 GIL） |
  | `get_results()` | 回傳 `List[np.ndarray[uint8]]` |
  | `get_input_byte_size()` | 回傳模型輸入 Byte 數 |

- **不需要 `-pthread`**（無多執行緒）

---

### V2 — `neuron_wrapper_v2.cpp` / `MakefileV2`

- **Header**：`RuntimeV2.h`
- **執行模式**：**非同步**，透過 Callback 通知完成
- **核心 API**：

  ```cpp
  NeuronRuntimeV2_create(path, nbThreads, &runtime_, backlog)
  NeuronRuntimeV2_enqueue(runtime_, req, &job_id)
  NeuronRuntimeV2_release(runtime_)   // 等待所有 Request 完成後釋放
  ```

- **Buffer Pool 大小**：`pool_size = nbThreads × 2`
  - 確保 I/O 不會因 Buffer 不足而卡住，同時不超額分配記憶體

- **Python 介面**（模組名 `neuron_sdk_wrapper_v2`）：

  | 方法 | 說明 |
  |---|---|
  | `__init__(dla_path, nbThreads=4, backlog=2048)` | 建立 V2 Runtime 與 Buffer Pool |
  | `enqueue(numpy_array, req_id)` | 非同步排入推論佇列；`req_id=-1` 代表 EOS 信號 |
  | `get_results()` | 阻塞等待並回傳 `(req_id, List[np.ndarray])` |

- **需要 `-pthread`**（使用 `std::thread`、`mutex`、`condition_variable`）

---

## 編譯指令

### V1（同步版）

```bash
# 在容器內執行
cd NeuronModule
make -f Makefile
```

### V2（非同步版）

```bash
make -f MakefileV2
```


## 架構圖

```
NeuronModule/
├── Makefile                          ← 編譯 V1 wrapper
│   └── neuron_wrapper.cpp                Neuron Runtime V1（同步）
│
├── MakefileV2                        ← 編譯 V2 wrapper（pool = N×2）
│   └── neuron_wrapper_v2.cpp             Neuron Runtime V2（非同步）
```

---

### 關鍵共通設定

| 項目 | 值 |
|---|---|
| 平台 | Genio 700 (MT8390) |
| 函式庫路徑 | `/lib/libneuronusdk_runtime.mtk.so` |
| Header 路徑 | `/usr/include/neuron/api/` |
| 編譯旗標 | `-O3 -Wall -shared -std=c++14 -fPIC` |
| V2 額外旗標 | `-pthread` |
