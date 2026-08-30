# Genio 700 (MT8390) Docker 環境專用 Makefile

CXX = g++
PYTHON_CONFIG = python3-config

# Pybind11 includes
PYBIND_INCLUDES = $(shell python3 -m pybind11 --includes)
PYTHON_INCLUDES = $(shell $(PYTHON_CONFIG) --includes)
PYTHON_EXT_SUFFIX = $(shell python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

# [關鍵修改 1] Library Path
# 你的 library 在 /lib/libneuronusdk_runtime.mtk.so.6
NEURON_LIB_PATH = -L/lib

# [關鍵修改 2] Library Name
# 對應 /lib/libneuronusdk_runtime.mtk.so.6，去除前綴 lib 和後綴 .so.6
# 連結器旗標 (-l) 會自動尋找 lib + 名稱 + .so
NEURON_LIBS = -lneuronusdk_runtime.mtk

# [關鍵修改 3] Header Path
# 你的 header 在 /usr/include/neuron/api/RuntimeAPI.h
# 我們加入 -I/usr/include/neuron/api 這樣程式碼裡的 #include "RuntimeAPI.h" 才能找到檔案
CXXFLAGS = -O3 -Wall -shared -std=c++14 -fPIC \
           $(PYBIND_INCLUDES) $(PYTHON_INCLUDES) \
           -I/usr/include/neuron/api

TARGET = neuron_sdk_wrapper$(PYTHON_EXT_SUFFIX)

all: $(TARGET)

$(TARGET): neuron_wrapper.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(NEURON_LIB_PATH) $(NEURON_LIBS)

clean:
	rm -f $(TARGET)