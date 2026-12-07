import argparse
import importlib
import os
from dataclasses import asdict
from itertools import chain
from pathlib import Path

import torch
import wandb
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from models.contrastive_model import ContrastiveModel
from torch_datasets.flickr_audio_image_dataset import FlickrAudioImageDataset
from torch_datasets.spoken_coco_dataset import SpokenCocoDataset
from torch_datasets.transforms import (
    Audio_TrainTransform,
    Audio_ValTransform,
    Img_TrainTransform,
    Img_ValTransform,
)
from training.checkpointing import load_checkpoint, read_wandb_run_id
from training.configs.baseline_config import Config
from training.loss import InfoNCE_Loss, MultiPositiveInfoNCE_Loss
from training.trainer import Trainer


def get_config(name: str) -> Config:
    try:
        module_name = f"training.configs.{name}"
        module = importlib.import_module(module_name)
        if hasattr(module, "Config"):
            config_cls = module.Config
            if isinstance(config_cls, type) and issubclass(config_cls, Config):
                return config_cls()
            elif isinstance(config_cls, Config):
                return config_cls
    except (ImportError, AttributeError) as e:
        print(f"Error loading config {name}: {e}")
        print("Using default Config")

    return Config()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training script for SAIL model")
    parser.add_argument(
        "--config", type=str, default="baseline_config", help="Name of the config file"
    )
    parser.add_argument(
        "--dataset",
        choices=("coco", "flickr"),
        default="coco",
        help="Dataset to use for training",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from a checkpoint (provide path)",
    )
    parser.add_argument(
        "--train-max-pairs",
        type=int,
        default=None,
        help="Use at most this many image-audio pairs for training",
    )
    parser.add_argument(
        "--val-max-pairs",
        type=int,
        default=None,
        help="Use at most this many image-audio pairs for validation",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Seed used to select a reproducible subset of pairs",
    )

    return parser.parse_args()


def build_model(config: Config) -> ContrastiveModel:
    model = ContrastiveModel(
        visual_model_name=config.visual_model_name,
        audio_model_name=config.audio_model_name,
        shared_dim=config.shared_dim,
        projection_type=config.projection_type,
        dropout=config.dropout,
        freeze_visual_backbone=config.freeze_visual_backbone,
        freeze_audio_backbone=config.freeze_audio_backbone,
    ).to(config.device)

    return model


def build_criterion(config: Config) -> InfoNCE_Loss:
    loss_classes = {
        "infonce": InfoNCE_Loss,
        "multi_positive": MultiPositiveInfoNCE_Loss,
    }
    if config.loss_type not in loss_classes:
        raise ValueError(
            f"Unknown loss_type {config.loss_type!r}; "
            f"choose one of {tuple(loss_classes)}"
        )
    criterion = loss_classes[config.loss_type](
        learn_temperature=config.learn_temperature,
        init_temperature=config.init_temperature,
    ).to(config.device)
    return criterion


def build_optimizer(
    config: Config, model: ContrastiveModel, criterion: InfoNCE_Loss
) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, param in chain(model.named_parameters(), criterion.named_parameters()):
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)

    optimizer = torch.optim.AdamW(
        lr=config.lr,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
        params=[
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
    )
    return optimizer


def build_dataloader(config: Config) -> tuple[DataLoader, DataLoader]:
    train_audio_cache = config.train_audio_embedding_cache
    val_audio_cache = config.val_audio_embedding_cache
    if config.advance_audio_transforms and train_audio_cache is not None:
        raise ValueError(
            "Advanced audio transforms cannot be used with cached train embeddings."
        )
    if config.freeze_audio_backbone:
        if not config.advance_audio_transforms:
            train_audio_cache = train_audio_cache or Path(
                config.checkpoint_dir, "train_audio_embeddings.pt"
            )
        val_audio_cache = val_audio_cache or Path(
            config.checkpoint_dir, "val_audio_embeddings.pt"
        )
        if train_audio_cache is not None and not train_audio_cache.is_file():
            train_audio_cache = None
        if not val_audio_cache.is_file():
            val_audio_cache = None

    if not config.freeze_audio_backbone and (
        config.train_audio_embedding_cache is not None
        or config.val_audio_embedding_cache is not None
    ):
        raise ValueError(
            "Audio embedding caches require freeze_audio_backbone=True."
        )

    train_img_transform = Img_TrainTransform(
        size=config.size,
        crop_scale=config.crop_scale,
        hflip_p=config.hflip_p,
        jitter_params=config.jitter_params,
        dataset=config.dataset,
    )
    audio_max_sec = (
        config.train_max_sec_f
        if config.dataset == "flickr"
        else config.train_max_sec
    )   
    train_audio_transform = Audio_TrainTransform(
        sample_rate=config.sample_rate,
        max_sec=audio_max_sec,
        normalize=config.normalize,
        advance_audio_transforms=config.advance_audio_transforms,
    )
    val_img_transform = Img_ValTransform(
        size=config.size,
        use_ccrop=config.use_ccrop,
        dataset=config.dataset,
    )
    audio_max_sec = (
        config.val_max_sec_f
        if config.dataset == "flickr"
        else config.val_max_sec
    )  
    val_audio_transform = Audio_ValTransform(
        sample_rate=config.sample_rate,
        max_sec=audio_max_sec,
        normalize=config.normalize,
    )

    if config.dataset == "coco":
        train_dataset = SpokenCocoDataset(
            img_dir=config.train_image_dir,
            audio_dir=config.train_audio_dir,
            ann_file=config.train_json_file,
            img_transform=train_img_transform,
            audio_transform=train_audio_transform,
            max_pairs=config.max_train_pairs,
            sample_seed=config.sample_seed,
            audio_embedding_cache=train_audio_cache,
        )
        val_dataset = SpokenCocoDataset(
            img_dir=config.val_image_dir,
            audio_dir=config.val_audio_dir,
            ann_file=config.val_json_file,
            img_transform=val_img_transform,
            audio_transform=val_audio_transform,
            max_pairs=config.max_val_pairs,
            sample_seed=config.sample_seed,
            audio_embedding_cache=val_audio_cache,
        )
    elif config.dataset == "flickr":
        if config.freeze_audio_backbone:
            if config.advance_audio_transforms:
                train_audio_cache = None
            else:
                train_audio_cache = (
                    config.train_audio_embedding_cache
                    or Path(
                        config.checkpoint_dir, "flickr8k_train_audio_embeddings.pt"
                    )
                )
            val_audio_cache = (
                config.val_audio_embedding_cache
                or Path(
                    config.checkpoint_dir, "flickr8k_val_audio_embeddings.pt"
                )
            )
            if train_audio_cache is not None and not train_audio_cache.is_file():
                train_audio_cache = None
            if not val_audio_cache.is_file():
                val_audio_cache = None
        train_dataset = FlickrAudioImageDataset(
            split="train",
            img_transform=train_img_transform,
            audio_transform=train_audio_transform,
            sample_rate=config.sample_rate,
            max_pairs=config.max_train_pairs,
            sample_seed=config.sample_seed,
            val_fraction=config.flickr_val_fraction,
            audio_embedding_cache=train_audio_cache,
        )
        val_dataset = FlickrAudioImageDataset(
            split="val",
            img_transform=val_img_transform,
            audio_transform=val_audio_transform,
            sample_rate=config.sample_rate,
            max_pairs=config.max_val_pairs,
            sample_seed=config.sample_seed,
            val_fraction=config.flickr_val_fraction,
            audio_embedding_cache=val_audio_cache,
        )
    else:
        raise ValueError(f"Unknown dataset {config.dataset!r}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("Training and validation datasets must not be empty")

    return train_loader, val_loader


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: Config, steps_per_epoch: int
) -> torch.optim.lr_scheduler.LambdaLR | None:
    if not config.use_cosine_schedule:
        return None
    total_steps = config.epochs * steps_per_epoch
    warmup_steps = config.warmup_epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    return scheduler


def resume_from_checkpoint(
    checkpoint_path: str,
    model: ContrastiveModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None,
    criterion: InfoNCE_Loss,
    device: str,
) -> tuple[int, float, int]:
    epoch, val_loss, epochs_without_improvement = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
    )
    model.to(device)
    print(f"Resumed from epoch {epoch}, best_val_loss: {val_loss:.4f}")
    return epoch + 1, val_loss, epochs_without_improvement


def init_wandb(config: Config, resume_run_id: str | None) -> None:
    if not config.use_wandb:
        return
    is_sweep = bool(os.environ.get("WANDB_SWEEP_ID"))
    wandb.init(
        name=None if is_sweep else config.name,
        entity=config.wandb_entity,
        project=config.wandb_project,
        group=config.wandb_group,
        tags=config.wandb_tags,
        config=asdict(config),
        id=resume_run_id,
        resume="allow",
    )


def apply_sweep_config(config: Config) -> Config:
    run = getattr(wandb, "run", None)
    if run is None:
        return config

    sweep = run.config
    config_fields = (
        "lr",
        "weight_decay",
        "adam_beta1",
        "adam_beta2",
        "adam_eps",
        "grad_clip_norm",
        "warmup_epochs",
        "shared_dim",
        "init_temperature",
        "hflip_p",
        "use_ccrop",
        "epochs",
        "batch_size",
        "use_amp",
        "visual_model_name",
        "freeze_visual_backbone",
        "freeze_audio_backbone",
        "audio_model_name",
        "early_stopping",
    )
    for field_name in config_fields:
        if field_name in sweep:
            setattr(config, field_name, sweep[field_name])

    if "crop_scale_min" in sweep:
        crop_scale_min = float(sweep["crop_scale_min"])
        if not 0 < crop_scale_min <= 1:
            raise ValueError("crop_scale_min must be greater than 0 and at most 1")
        config.crop_scale = (crop_scale_min, 1.0)

    if "use_jitter" in sweep:
        config.jitter_params = (
            (0.4, 0.4, 0.2, 0.1) if sweep["use_jitter"] else None
        )
    return config


def main() -> None:
    args = parse_args()
    config = get_config(args.config)
    config.dataset = args.dataset
    if args.train_max_pairs is not None:
        config.max_train_pairs = args.train_max_pairs
    if args.val_max_pairs is not None:
        config.max_val_pairs = args.val_max_pairs
    if args.sample_seed is not None:
        config.sample_seed = args.sample_seed
    print(f"Using config: {config.name}")

    init_wandb(config, read_wandb_run_id(args.resume))

    try:
        run = getattr(wandb, "run", None)
        if config.use_wandb and run is not None:
            wandb_config = run.config
            config = apply_sweep_config(config)
            if os.environ.get("WANDB_SWEEP_ID"):
                config.name = f"{config.name}_{run.id}"
                run.name = config.name
                wandb_config.update({"name": config.name}, allow_val_change=True)

        train_loader, val_loader = build_dataloader(config)
        model = build_model(config)
        criterion = build_criterion(config)
        optimizer = build_optimizer(config, model, criterion)
        scheduler = build_scheduler(optimizer, config, len(train_loader))

        if args.resume is not None:
            (
                start_epoch,
                best_val_loss,
                epochs_without_improvement,
            ) = resume_from_checkpoint(
                args.resume,
                model,
                optimizer,
                scheduler,
                criterion,
                config.device,
            )
        else:
            start_epoch, best_val_loss, epochs_without_improvement = (
                1,
                float("inf"),
                0,
            )

        trainer = Trainer(
            config=config,
            criterion=criterion,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            start_epoch=start_epoch,
            best_val_loss=best_val_loss,
            epochs_without_improvement=epochs_without_improvement,
        )
        trainer.fit(train_loader, val_loader)
    finally:
        if config.use_wandb:
            wandb.finish()


if __name__ == "__main__":
    main()
