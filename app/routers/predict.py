from fastapi import APIRouter

from app.schemas.sensor import SensorData, PredictResponse
from app.services.inference import predict
from app.services.line_notify import send_notification

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
async def predict_activity(sensor_data: SensorData):
    """
    接收 ESP32 傳來的加速度計資料，回傳活動辨識結果

    ESP32 送來的 JSON 格式：
    {
        "data": [[ax, ay, az], [ax, ay, az], ...]  // 300 筆
    }
    """
    activity, confidence, all_probs = predict(sensor_data.data)

    # 發送 LINE 通知
    await send_notification(activity, confidence)

    return PredictResponse(
        activity=activity,
        confidence=confidence,
        all_probabilities=all_probs,
    )
