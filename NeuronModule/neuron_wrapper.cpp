#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <iostream>
#include <vector>
#include <memory>
#include <cstring> // for memcpy
#include <stdexcept>

#include "RuntimeAPI.h"

namespace py = pybind11;

class NeuronInference {
public:
    NeuronInference(const std::string& dla_path) {
        // 1. 建立 Neuron Runtime
        EnvOptions options = {};
        options.deviceKind = kEnvOptHardware;
        
        if (NeuronRuntime_create(&options, &runtime_) != NEURONRUNTIME_NO_ERROR) {
            throw std::runtime_error("Failed to create Neuron Runtime.");
        }

        // 2. 載入模型
        if (NeuronRuntime_loadNetworkFromFile(runtime_, dla_path.c_str()) != NEURONRUNTIME_NO_ERROR) {
            NeuronRuntime_release(runtime_);
            throw std::runtime_error("Failed to load DLA file.");
        }

        // 3. 獲取 Input 資訊並預先分配記憶體 (使用 uint8_t 作為通用單位)
        size_t input_size = 0;
        NeuronRuntime_getInputSize(runtime_, 0, &input_size);
        input_sizes_.push_back(input_size);
        
        // 分配固定的 Input Buffer (Bytes)
        fixed_input_buffer_.resize(input_size);

        // 4. 獲取 Output 資訊並預先分配記憶體
        int out_idx = 0;
        while (true) {
            size_t out_size = 0;
            if (NeuronRuntime_getOutputSize(runtime_, out_idx, &out_size) == NEURONRUNTIME_NO_ERROR) {
                output_sizes_.push_back(out_size);
                // 分配固定的 Output Buffer (Bytes)
                std::vector<uint8_t> buffer(out_size);
                fixed_output_buffers_.push_back(buffer);
                out_idx++;
            } else {
                break;
            }
        }
        
        // 5. Warm-up (使用空數據預熱，確保第一次 inference 不會因為 initialization 變慢)
        BufferAttribute attr = { .ionFd = -1 };
        NeuronRuntime_setInput(runtime_, 0, fixed_input_buffer_.data(), input_sizes_[0], attr);
        for (size_t i = 0; i < output_sizes_.size(); ++i) {
             NeuronRuntime_setOutput(runtime_, i, fixed_output_buffers_[i].data(), output_sizes_[i], attr);
        }
        NeuronRuntime_inference(runtime_);
    }

    ~NeuronInference() {
        if (runtime_) {
            NeuronRuntime_release(runtime_);
            runtime_ = nullptr;
        }
    }

    // --- 階段 1: 載入資料 (Python 呼叫) ---
    // 接受任意類型的 numpy array，只要 byte size 對得上
    void load_data(py::buffer input_array) {
        py::buffer_info buf_info = input_array.request();
        
        // 計算輸入資料的總 Byte 數 (例如: 640*640*3 * 4 bytes for float, * 1 byte for int8)
        size_t input_bytes = buf_info.size * buf_info.itemsize;

        if (input_bytes != input_sizes_[0]) {
            throw std::runtime_error(
                "Input size mismatch. Model expects " + std::to_string(input_sizes_[0]) + 
                " bytes, but received " + std::to_string(input_bytes) + " bytes."
            );
        }

        // A. 複製資料到 C++ 固定 Buffer
        std::memcpy(fixed_input_buffer_.data(), buf_info.ptr, input_bytes);

        // B. 設定 Input/Output 到 Driver (觸發 Driver 內部的複製/映射)
        BufferAttribute attr = { .ionFd = -1 };
        
        if (NeuronRuntime_setInput(runtime_, 0, fixed_input_buffer_.data(), input_sizes_[0], attr) != NEURONRUNTIME_NO_ERROR) {
             throw std::runtime_error("Failed to set input.");
        }

        for (size_t i = 0; i < output_sizes_.size(); ++i) {
            if (NeuronRuntime_setOutput(runtime_, i, fixed_output_buffers_[i].data(), output_sizes_[i], attr) != NEURONRUNTIME_NO_ERROR) {
                throw std::runtime_error("Failed to set output " + std::to_string(i));
            }
        }
    }

    // --- 階段 2: 純推論 ---
    void inference() {
        int ret;
        {
            // 釋放 Python GIL (Global Interpreter Lock)
            // 這會允許其他 Python Threads (如影像讀取、前處理) 在 NPU 推論時平行執行
            py::gil_scoped_release release; 
            ret = NeuronRuntime_inference(runtime_);
        } // 離開此 scope 時自動重新取得 GIL
        
        if (ret != NEURONRUNTIME_NO_ERROR) {
            throw std::runtime_error("Inference failed.");
        }
    }

    // --- 階段 3: 取回結果 ---
    // 回傳 uint8 (Bytes) 列表，由 Python 端決定如何解析 (view as float or int8)
    std::vector<py::array_t<uint8_t>> get_results() {
        std::vector<py::array_t<uint8_t>> result_list;
        result_list.reserve(fixed_output_buffers_.size());
        
        for (const auto& buffer : fixed_output_buffers_) {
            result_list.push_back(py::array_t<uint8_t>(buffer.size(), buffer.data()));
        }
        return result_list;
    }

    // 輔助函式：回傳模型預期的輸入 Byte 大小
    size_t get_input_byte_size() const {
        return input_sizes_.empty() ? 0 : input_sizes_[0];
    }

private:
    void* runtime_ = nullptr;
    std::vector<size_t> input_sizes_;
    std::vector<size_t> output_sizes_;
    
    // 使用 uint8_t 支援所有資料型態
    std::vector<uint8_t> fixed_input_buffer_;
    std::vector<std::vector<uint8_t>> fixed_output_buffers_;
};

PYBIND11_MODULE(neuron_sdk_wrapper, m) {
    py::class_<NeuronInference>(m, "NeuronInference")
        .def(py::init<const std::string&>())
        .def("load_data", &NeuronInference::load_data)
        .def("inference", &NeuronInference::inference)
        .def("get_results", &NeuronInference::get_results)
        .def("get_input_byte_size", &NeuronInference::get_input_byte_size);
}