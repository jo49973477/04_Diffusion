from pydantic import BaseModel, Field
import hydra
from omegaconf import DictConfig, OmegaConf

class EncoderConfig(BaseModel):
    timestamp: int = Field(ge=1)
    beta_start: float = Field(gt=0, lt=1)
    beta_end: float = Field(gt=0, lt=1)

class DecoderConfig(BaseModel):
    image_channels: int = Field(ge=1)
    down_channels: tuple[int, ...] = (64, 128, 256)
    up_channels: tuple[int, ...] = (256, 128, 64)   
    out_dim: int = Field(ge=1)
    time_emb_dim: int = Field(ge=1)

class TrainerConfig(BaseModel):
    img_size: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0, lt=1)
    checkpoint: str

class MainConfig(BaseModel):
    trainer: TrainerConfig
    encoder: EncoderConfig
    decoder: DecoderConfig


if __name__ == "__main__":
    # 1. Hydra 초기화 (config_path는 현재 파일 대비 상대 경로)
    with hydra.initialize(version_base=None, config_path="conf"):
        # 2. 설정을 하나로 합치기 (defaults에 정의된 파일들을 실제로 다 불러옴)
        cfg = hydra.compose(config_name="config")
        
        # 3. OmegaConf 객체를 일반 딕셔너리로 변환
        raw_config = OmegaConf.to_container(cfg, resolve=True)
        
        print(f"DEBUG: raw_config content -> {raw_config}")
        
        # 4. 이제 Pydantic 모델로 검증
        try:
            main_cfg = MainConfig(**raw_config)
            print("✅ Config validation successful!")
            print(f"main_cfg: {main_cfg}")
        except Exception as e:
            print(f"❌ Validation failed: {e}")