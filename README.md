# HAR Server

Human Activity Recognition API — 接收 ESP32 加速度計資料，透過 Resnet 模型辨識人體活動，並發送 LINE 通知。

## 專案結構

```
20-har-server/
├── .env                             # LINE Token、模型路徑設定
├── pyproject.toml                   # uv 專案 (Python 3.12)
├── Dockerfile                       # Docker 建置設定
├── docker-compose.yml               # Docker Compose 啟動設定
├── app/
│   ├── main.py                      # FastAPI 入口，啟動時載入模型
│   ├── config.py                    # 從 .env 讀取設定
│   ├── routers/
│   │   └── predict.py               # POST /predict endpoint
│   ├── services/
│   │   ├── inference.py             # 模型載入 + 前處理 + 推論
│   │   └── line_notify.py           # LINE Notify 發送
│   └── schemas/
│       └── sensor.py                # 請求/回應的 Pydantic 模型
└── model_weights/
    └── (放訓練好的 .pt 權重檔)
```

## 使用前準備

1. **放入模型權重** — 把 Step 1 訓練產出的 `.pt` 檔複製到 `model_weights/trained_model.pt`
2. **設定環境變數** — 在 `.env` 中填入：
   ```
   MODEL_WEIGHT_PATH=model_weights/trained_model.pt
   LINE_NOTIFY_TOKEN=your_line_notify_token_here
   DEVICE=cpu
   ```

## 啟動方式

### 本機開發（uv）

```bash
cd D:\NCU-DBSE\Projects\20-har-server
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker 部署

```bash
# 建置 + 啟動
docker compose up --build

# 背景執行
docker compose up -d --build

# 停止
docker compose down
```

> **注意**：`inference.py` 目前透過 `sys.path` 引用 `17-ssl-wearables-main` 專案的 `Resnet` 模型類別。
> Docker 容器內不會有該路徑，部署前需要將 `sslearning/` 目錄複製進本專案，或在 Dockerfile 中加入該依賴。

## API 規格

### `POST /predict`

ESP32 傳送加速度計資料，回傳活動辨識結果。

**請求格式：**

```json
{
    "data": [
        [ax, ay, az],
        [ax, ay, az],
        ...
    ]
}
```

> `data` 為 300 筆 `[ax, ay, az]`（10 秒 x 30Hz）

**回應格式：**

```json
{
    "activity": "walking",
    "confidence": 0.923,
    "all_probabilities": {"catch": 0.01, "walking": 0.923, "...": "..."}
}
```

### `GET /health`

健康檢查，回傳 `{"status": "ok"}`。
