import os
import sys
import time
import threading
import numpy as np
from multiprocessing import Process, Queue

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT_DIR)
NEURON_MODULE_DIR = os.path.join(PROJECT_ROOT, "NeuronModule")

# 加入 NeuronModule 路徑以確保能載入 neuron_sdk_wrapper
sys.path.append(NEURON_MODULE_DIR)

WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "LayerSensing", "TrackNet", "Tracknet1000", "weights")

DLA_FILES = [
    # "best.tflite.mdla3.dla",
    # "best_core1_relax.dla",
    "best_core1_relax_opt3.dla",
    # "best_accurate.dla",
    # "best_fast.dla"
    # "best_core4_relax.dla"
]

def benchmark_v1(dla_path, iterations, q):
    # 在 subprocess 內 import 避免 class name 衝突
    from neuron_sdk_wrapper import NeuronInference as NeuronInferenceV1
    
    print(f"[{os.path.basename(dla_path)}] --- Benchmarking V1 ---")
    model = NeuronInferenceV1(dla_path)
    
    # 取得模型預期的 input size 並產生假資料
    input_size = model.get_input_byte_size()
    dummy_input = np.zeros(input_size, dtype=np.uint8)
    
    # Warmup
    print("Warming up V1 (10 iterations)...")
    for _ in range(10):
        model.load_data(dummy_input)
        model.inference()
        _ = model.get_results()
        
    print(f"Running V1 pure inference for {iterations} iterations...")
    start_time = time.time()
    for _ in range(iterations):
        model.load_data(dummy_input)
        model.inference()
        _ = model.get_results()
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time_ms = (total_time / iterations) * 1000
    fps = iterations / total_time * 10
    print(f"-> V1 Result: Avg Time = {avg_time_ms:.2f} ms, FPS = {fps:.2f}\n")
    
    # 傳回 input size 給主程式
    q.put(input_size)
    del model

def benchmark_v2(dla_path, input_size, iterations):
    # 在 subprocess 內 import 避免 class name 衝突
    from neuron_sdk_wrapper_v2 import NeuronInference as NeuronInferenceV2
    
    print(f"[{os.path.basename(dla_path)}] --- Benchmarking V2 ---")
    # 開啟 4 個執行緒
    model = NeuronInferenceV2(dla_path, nbThreads=4, backlog=2048)
    dummy_input = np.zeros(input_size, dtype=np.uint8)
    
    # Warmup
    print("Warming up V2 (10 iterations)...")
    for i in range(10):
        model.enqueue(dummy_input, i)
        model.get_results()
        
    print(f"Running V2 asynchronous inference for {iterations} iterations...")
    
    # 建立 fetcher 執行緒來接收結果
    def fetcher():
        received = 0
        while received < iterations:
            req_id, res = model.get_results()
            if req_id != -1:
                received += 1
                
    fetch_thread = threading.Thread(target=fetcher)
    
    start_time = time.time()
    fetch_thread.start()
    
    for i in range(iterations):
        model.enqueue(dummy_input, i)
        
    fetch_thread.join()
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time_ms = (total_time / iterations) * 1000
    fps = iterations / total_time * 10
    print(f"-> V2 Result: Avg Time = {avg_time_ms:.2f} ms, FPS = {fps:.2f}\n")
    
    # 傳送 EOS 信號讓 Queue 清空
    model.enqueue(dummy_input, -1)
    del model

if __name__ == "__main__":
    ITERATIONS = 100
    
    for dla in DLA_FILES:
        dla_path = os.path.join(WEIGHTS_DIR, dla)
        if not os.path.exists(dla_path):
            print(f"Warning: Model file not found: {dla_path}")
            continue
            
        try:
            q = Queue()
            
            # 使用 multiprocessing 隔離 V1 與 V2 的環境，避免 C++ extension 的 Type Register 衝突
            p1 = Process(target=benchmark_v1, args=(dla_path, ITERATIONS, q))
            p1.start()
            p1.join()
            
            if p1.exitcode != 0:
                print(f"V1 process exited with error code {p1.exitcode}")
                continue
                
            input_size = q.get()
            
            p2 = Process(target=benchmark_v2, args=(dla_path, input_size, ITERATIONS))
            p2.start()
            p2.join()
            
            if p2.exitcode != 0:
                print(f"V2 process exited with error code {p2.exitcode}")
            
            print("="*50)
        except Exception as e:
            print(f"Error benchmarking {dla}: {e}")
