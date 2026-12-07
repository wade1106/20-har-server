from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.routers.predict import router as predict_router
from app.services.inference import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 啟動時載入模型（只載入一次）
    load_model()
    yield


app = FastAPI(title="HAR Server", description="Human Activity Recognition API", lifespan=lifespan)
app.include_router(predict_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
