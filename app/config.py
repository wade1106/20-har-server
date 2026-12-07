from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_weight_path: str = "model_weights/trained_model.pt"
    line_notify_token: str = ""
    device: str = "cpu"

    # 模型參數（與訓練時一致）
    num_classes: int = 18
    epoch_len: int = 10
    sample_rate: int = 30
    input_size: int = 300  # epoch_len * sample_rate

    model_config = {"env_file": ".env"}


settings = Settings()
