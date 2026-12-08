from dataclasses import dataclass
from typing import Tuple

from training.configs.baseline_config import Config as Baseline


@dataclass
class Config(Baseline):
    name: str = "final_finetune_model"
    epochs: int = 20
    early_stopping: bool = True
    early_stopping_patience: int = 3

    # Best-so-far sweep hyperparameters
    lr: float = 0.00014129312177145912
    weight_decay: float = 0.0000541881279052449
    adam_beta1: float = 0.9251577957382192
    adam_beta2: float = 0.9725590782325876
    adam_eps: float = 1e-7
    grad_clip_norm: float = 1.0 # type: ignore
    init_temperature: float = 0.0963017108608665
    shared_dim: int = 512
    warmup_epochs: int = 2

    # Training settings used by the winning run
    batch_size: int = 32
    use_amp: bool = True
    use_cosine_schedule: bool = True
    learn_temperature: bool = True

    # Models
    audio_model_name: str = "ntu-spml/distilhubert"
    visual_model_name: str = "clip"
    freeze_audio_backbone: bool = False
    freeze_visual_backbone: bool = True

    # Loss and augmentation
    loss_type: str = "multi_positive"
    crop_scale: Tuple[float, float] | None = (0.5, 1.0)
    hflip_p: float | None = 0.5
    jitter_params: Tuple[float, float, float, float] | None = (
        0.4, 0.4, 0.2, 0.1
    )