from dataclasses import dataclass, field
from typing import List, Tuple

from training.configs.baseline_config import Config as Baseline


@dataclass
class Config(Baseline):
    name: str = "final_model"
    epochs: int = 20

    crop_scale: Tuple[float, float] | None = (0.5, 1.0)
    hflip_p: float | None = 0.5
    jitter_params: Tuple[float, float, float, float] | None = (0.4, 0.4, 0.2, 0.1)
    freeze_audio_backbone: bool = False
    loss_type: str = "multi_positive"
    visual_model_name: str = "clip"
    