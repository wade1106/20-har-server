import sys
import copy

import numpy as np
import torch
from scipy.interpolate import interp1d

from app.config import settings

# 將 ssl-wearables 專案加入 sys.path，以便 import Resnet
SSL_PROJECT_PATH = "D:/NCU-DBSE/Projects/17-ssl-wearables-main"
if SSL_PROJECT_PATH not in sys.path:
    sys.path.insert(0, SSL_PROJECT_PATH)

from sslearning.models.accNet import Resnet  # noqa: E402

LABELS = sorted([
    "catch", "chips", "clapping", "dribbling", "drinking", "folding",
    "jogging", "kicking", "pasta", "sandwich", "sitting", "soup",
    "stairs", "standing", "teeth", "typing", "walking", "writing",
])

_model = None


def resize(X: np.ndarray, length: int, axis: int = 1) -> np.ndarray:
    length_orig = X.shape[axis]
    t_orig = np.linspace(0, 1, length_orig, endpoint=True)
    t_new = np.linspace(0, 1, length, endpoint=True)
    return interp1d(t_orig, X, kind="linear", axis=axis, assume_sorted=True)(t_new)


def load_model() -> None:
    """啟動時呼叫，將模型載入記憶體（只載入一次）"""
    global _model
    model = Resnet(
        output_size=settings.num_classes,
        is_eva=True,
        resnet_version=1,
        epoch_len=settings.epoch_len,
    )
    state_dict = torch.load(settings.model_weight_path, map_location=settings.device)

    # 處理分散式訓練的 key 前綴
    cleaned = copy.deepcopy(state_dict)
    if next(iter(cleaned)).startswith("module."):
        cleaned = {k.partition("module.")[2]: v for k, v in cleaned.items()}

    model.load_state_dict(cleaned)
    model.to(settings.device, dtype=torch.float)
    model.eval()
    _model = model
    print(f"Model loaded from {settings.model_weight_path}")


def preprocess(data: list[list[float]]) -> torch.Tensor:
    """
    將 ESP32 傳來的 [[ax,ay,az], ...] 轉為模型輸入 tensor
    輸入: list of [ax, ay, az]，長度約 300 (10s * 30Hz)
    輸出: tensor shape (1, 3, INPUT_SIZE)
    """
    X = np.array(data, dtype="f4")  # (T, 3)
    X = X[np.newaxis, :]  # (1, T, 3)

    if X.shape[1] != settings.input_size:
        X = resize(X, settings.input_size)

    X = np.transpose(X, (0, 2, 1))  # (1, 3, T)
    return torch.from_numpy(X)


def predict(data: list[list[float]]) -> tuple[str, float, dict[str, float]]:
    """
    執行推論
    回傳: (預測活動名稱, 信心度, 所有類別機率 dict)
    """
    X_tensor = preprocess(data)

    with torch.no_grad():
        X_tensor = X_tensor.to(settings.device, dtype=torch.float)
        logits = _model(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(torch.argmax(logits, dim=1).cpu().item())

    activity = LABELS[pred_idx]
    confidence = float(probs[pred_idx])
    all_probs = {label: float(p) for label, p in zip(LABELS, probs)}

    return activity, confidence, all_probs
