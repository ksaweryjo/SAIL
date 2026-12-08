import argparse
from importlib import import_module

import torch

from models.contrastive_model import ContrastiveModel
from training.configs.baseline_config import Config as BaselineConfig
from utils.profiler import flop_stats, model_stats, print_stats, vram_stats


def load_config(config_module: str) -> BaselineConfig:
    module = import_module(f"training.configs.{config_module}")
    config_type = module.Config
    if not isinstance(config_type, type) or not issubclass(
        config_type, BaselineConfig
    ):
        raise TypeError(f"{config_module}.Config must subclass BaselineConfig")
    return config_type()


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile a configured SAIL model")
    parser.add_argument(
        "--config",
        default="final_config",
        help="Config module under training.configs (default: final_config)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(config.device)
    model = ContrastiveModel(
        visual_model_name=config.visual_model_name,
        audio_model_name=config.audio_model_name,
        shared_dim=config.shared_dim,
        projection_type=config.projection_type,
        dropout=config.dropout,
        freeze_visual_backbone=config.freeze_visual_backbone,
        freeze_audio_backbone=config.freeze_audio_backbone,
    ).eval()

    audio_length = int(config.sample_rate * config.val_max_sec)
    sample_input = (
        torch.randn(1, audio_length),
        torch.randn(1, 3, config.size, config.size),
        torch.ones(1, audio_length, dtype=torch.long),
    )

    print(f"Profiling {config.name} on {device} (BF16)")
    flops = flop_stats(model, sample_input)
    stats = model_stats(model, use_bf16=True)
    stats.update(flops)
    stats.update(
        vram_stats(
            model,
            device,
            sample_input,
            use_bf16=True,
        )
    )
    print_stats(config.name, stats)


if __name__ == "__main__":
    main()
