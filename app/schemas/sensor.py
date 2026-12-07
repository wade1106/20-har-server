from pydantic import BaseModel


class SensorData(BaseModel):
    """ESP32 傳來的加速度計資料"""
    # 300 筆 [ax, ay, az]，每筆 3 個浮點數
    data: list[list[float]]


class PredictResponse(BaseModel):
    """推論結果回傳格式"""
    activity: str
    confidence: float
    all_probabilities: dict[str, float]
