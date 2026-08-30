# CameraSensor_MTK

這是一個邊緣感測節點專案。

## 快速開始 (Quick Start)

你可以透過 `docker-compose.yml` 來開啟邊緣感測節點：

```bash
docker compose up -d
```

## 設定檔與參數 (Configuration)

專案中包含以下重要的設定與參數位置：

- **MQTT Broker 設定**: 請在根目錄下的 `config` 檔案中設定 `mqtt-broker` 的 IP 位址。
- **相機參數**: 相關的相機參數存放在 `Reader/Image_Source/config` 目錄中。

## 模組介紹 (Modules)

- **`NeuronModule/`**: 這是自訂的 NPU 推論引擎。詳細的使用方式與說明請參考該目錄內獨立的 README 檔案。
- **`LayerSensing/TrackNet/Tracknet1000/`**: 此為感測層的具體實作。詳細的架構與說明也請參考該目錄內獨立的 README 檔案。