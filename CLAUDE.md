# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

HAR (Human Activity Recognition) Server — a FastAPI service that receives accelerometer data from ESP32 devices, runs inference through a ResNet model to classify human activities (18 classes), and sends LINE Notify alerts with results.

## Commands

```bash
# Run dev server
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

# Docker build + run
docker compose up --build

# Install dependencies
uv sync
```

There are no tests or linting configured yet.

## Architecture

**Request flow:** ESP32 → `POST /predict` → preprocess → ResNet inference → LINE Notify → response

- `app/main.py` — FastAPI app with lifespan that loads the model once at startup
- `app/config.py` — `Settings` via pydantic-settings, reads from `.env` (model path, LINE token, device, model params)
- `app/routers/predict.py` — Single `POST /predict` endpoint; calls inference then LINE notify
- `app/services/inference.py` — Model loading, preprocessing (resize via scipy interpolation), and prediction
- `app/services/line_notify.py` — Async LINE Notify HTTP calls via httpx
- `app/schemas/sensor.py` — Pydantic models for request (`SensorData`) and response (`PredictResponse`)

## Key Details

- **External dependency:** `inference.py` imports `Resnet` from a sibling project (`17-ssl-wearables-main`) via `sys.path` injection. This path is hardcoded and won't work in Docker without copying `sslearning/` into the project.
- **Model input:** 300 samples of `[ax, ay, az]` (10s × 30Hz). Input is resized if length differs from `input_size` (300).
- **18 activity labels:** catch, chips, clapping, dribbling, drinking, folding, jogging, kicking, pasta, sandwich, sitting, soup, stairs, standing, teeth, typing, walking, writing
- **Model weights** go in `model_weights/trained_model.pt` (not committed)
- **Environment variables:** `MODEL_WEIGHT_PATH`, `LINE_NOTIFY_TOKEN`, `DEVICE` (see `.env`)
- Python 3.12, managed with `uv`. PyTorch uses CPU-only wheels via custom index.
