#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <iostream>
#include <vector>
#include <memory>
#include <cstring>
#include <stdexcept>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include "RuntimeV2.h" // 改用 V2 的 Header

namespace py = pybind11;

class NeuronInference;

// 用來傳遞給 Callback 的 Context
struct ReqInfo {
    int buffer_idx;
    int req_id;
    NeuronInference* self;
};

// 儲存單一 In-flight 請求的記憶體與描述符
struct BufferSet {
    std::vector<uint8_t> input;
    std::vector<std::vector<uint8_t>> outputs;
    std::vector<IOBuffer> input_desc;
    std::vector<IOBuffer> output_desc;
};

class NeuronInference {
public:
    // 預設開啟 4 個執行緒以發揮並行效能
    NeuronInference(const std::string& dla_path, size_t nbThreads = 4, size_t backlog = 2048) {
        // 1. 建立 Neuron Runtime V2
        if (NeuronRuntimeV2_create(dla_path.c_str(), nbThreads, &runtime_, backlog) != NEURONRUNTIME_NO_ERROR) {
            throw std::runtime_error("Failed to create Neuron Runtime V2.");
        }

        // 2. 獲取 Input/Output 數量與大小
        size_t nbInput = 0, nbOutput = 0;
        NeuronRuntimeV2_getInputNumber(runtime_, &nbInput);
        NeuronRuntimeV2_getOutputNumber(runtime_, &nbOutput);

        for (size_t i = 0; i < nbInput; ++i) {
            size_t sz = 0;
            NeuronRuntimeV2_getInputSize(runtime_, i, &sz);
            input_sizes_.push_back(sz);
        }
        for (size_t i = 0; i < nbOutput; ++i) {
            size_t sz = 0;
            NeuronRuntimeV2_getOutputSize(runtime_, i, &sz);
            output_sizes_.push_back(sz);
        }

        // 3. 預先分配 Buffer Pool。Pool 大小設定為執行緒數的兩倍，確保 IO 不會卡住
        size_t pool_size = nbThreads * 2; 
        buffer_sets_.resize(pool_size);
        for (size_t i = 0; i < pool_size; ++i) {
            buffer_sets_[i].input.resize(input_sizes_[0]);
            
            // 直接呼叫 RuntimeV2.h 提供的建構子：IOBuffer(void* buffer, size_t length, int fd, int offset = 0)
            buffer_sets_[i].input_desc.push_back(
                IOBuffer(buffer_sets_[i].input.data(), input_sizes_[0], -1, 0)
            );
            
            for (size_t j = 0; j < nbOutput; ++j) {
                buffer_sets_[i].outputs.emplace_back(output_sizes_[j]);
                
                // 同樣使用明確的建構子
                buffer_sets_[i].output_desc.push_back(
                    IOBuffer(buffer_sets_[i].outputs[j].data(), output_sizes_[j], -1, 0)
                );
            }
            free_queue_.push(i);
        }
    }

    ~NeuronInference() {
        if (runtime_) {
            NeuronRuntimeV2_release(runtime_); // 釋放 V2 Runtime 資源 (會等待所有 Request 完成)
            runtime_ = nullptr;
        }
    }

    // Neuron Runtime 完成推論後，底層 Thread 會呼叫這個 Callback
    static void finish_callback(uint64_t job_id, void* opaque, int status) {
        ReqInfo* info = static_cast<ReqInfo*>(opaque);
        NeuronInference* self = info->self;
        
        // 將完成的任務推入 done_queue_，通知 Python 端可以領取了
        std::lock_guard<std::mutex> lock(self->done_mutex_);
        self->done_queue_.push(info);
        self->done_cv_.notify_one();
    }

    // --- 階段 1: 將資料排入 V2 佇列 (Asynchronous) ---
    void enqueue(py::buffer input_array, int req_id) {
        py::buffer_info buf_info = input_array.request();
        
        // 特殊信號處理：若 req_id == -1 代表 EOS (End Of Stream)
        if (req_id == -1) {
            ReqInfo* eos_info = new ReqInfo{-1, -1, this};
            std::lock_guard<std::mutex> lock(done_mutex_);
            done_queue_.push(eos_info);
            done_cv_.notify_one();
            return;
        }

        size_t input_bytes = buf_info.size * buf_info.itemsize;
        if (input_bytes != input_sizes_[0]) {
            throw std::runtime_error("Input size mismatch.");
        }

        int idx = -1;
        {
            // 釋放 Python GIL 以避免 Deadlock，同時等待直到有空閒的 Buffer 可用
            py::gil_scoped_release release;
            std::unique_lock<std::mutex> lock(free_mutex_);
            free_cv_.wait(lock, [this]() { return !free_queue_.empty(); });
            idx = free_queue_.front();
            free_queue_.pop();
            
            // 將影像資料 Copy 至內部固定的 Buffer
            std::memcpy(buffer_sets_[idx].input.data(), buf_info.ptr, input_bytes);

            // 準備 V2 非同步請求
            AsyncInferenceRequest req = {};
            req.inputs = buffer_sets_[idx].input_desc.data();
            req.outputs = buffer_sets_[idx].output_desc.data();
            req.finish_cb = finish_callback;
            
            ReqInfo* info = new ReqInfo{idx, req_id, this};
            req.opaque = info;

            // 將請求推入 Neuron 佇列
            uint64_t job_id = 0;
            if (NeuronRuntimeV2_enqueue(runtime_, req, &job_id) != NEURONRUNTIME_NO_ERROR) {
                delete info;
                free_queue_.push(idx);
                free_cv_.notify_one();
                throw std::runtime_error("Failed to enqueue AsyncInferenceRequest.");
            }
        }
    }

    // --- 階段 2: 取回結果 (Blocking until ready) ---
    py::tuple get_results() {
        ReqInfo* info = nullptr;
        {
            // 釋放 GIL，等待直到有完成的請求
            py::gil_scoped_release release;
            std::unique_lock<std::mutex> lock(done_mutex_);
            done_cv_.wait(lock, [this]() { return !done_queue_.empty(); });
            info = done_queue_.front();
            done_queue_.pop();
        }

        // EOS 信號處理
        if (info->req_id == -1) {
            delete info;
            return py::make_tuple(-1, py::none());
        }

        int idx = info->buffer_idx;
        int req_id = info->req_id;
        delete info;

        // 將結果封裝成 Python List
        py::list out_list;
        for (size_t j = 0; j < output_sizes_.size(); ++j) {
            auto result_array = py::array_t<uint8_t>(output_sizes_[j]);
            std::memcpy(result_array.mutable_data(), buffer_sets_[idx].outputs[j].data(), output_sizes_[j]);
            out_list.append(result_array);
        }

        // 歸還 Buffer 給 Queue
        {
            std::lock_guard<std::mutex> lock(free_mutex_);
            free_queue_.push(idx);
            free_cv_.notify_one();
        }

        return py::make_tuple(req_id, out_list);
    }

private:
    void* runtime_ = nullptr;
    std::vector<size_t> input_sizes_;
    std::vector<size_t> output_sizes_;
    
    std::vector<BufferSet> buffer_sets_;
    
    std::queue<int> free_queue_;
    std::mutex free_mutex_;
    std::condition_variable free_cv_;

    std::queue<ReqInfo*> done_queue_;
    std::mutex done_mutex_;
    std::condition_variable done_cv_;
};

PYBIND11_MODULE(neuron_sdk_wrapper_v2, m) {
    py::class_<NeuronInference>(m, "NeuronInference")
        .def(py::init<const std::string&, size_t, size_t>(), py::arg("dla_path"), py::arg("nbThreads") = 4, py::arg("backlog") = 2048)
        .def("enqueue", &NeuronInference::enqueue)
        .def("get_results", &NeuronInference::get_results);
}
