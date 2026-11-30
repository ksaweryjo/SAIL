from dataclasses import dataclass, field
from typing import List

from training.configs.baseline_config import Config as Baseline


@dataclass
class Config(Baseline):
    name: str = "custom_audio"
    
    # Experiment parameters
    audio_model_name: str = "custom"
    freeze_audio_backbone: bool = False
    loss_type: str = "multi_positive"
    
    # wandb
    wandb_group: str = "audio_encoder"
    wandb_tags: List[str] = field(
        default_factory=lambda: ["custom_audio", "multipos", "temp_on", "linear", "frozen_audio", "frozen_image"]
    )
