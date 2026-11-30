import math
from typing import cast

import torch
import torch.nn as nn
from transformers import HubertModel


class TransformerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(256)
        self.attention = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(0.1)
        self.feedforward_norm = nn.LayerNorm(256)
        self.feedforward = nn.Sequential(
            nn.Linear(256, 768),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(768, 256),
            nn.Dropout(0.1),
        )

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        normalized = self.attention_norm(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        x = x + self.attention_dropout(attended)
        return x + self.feedforward(self.feedforward_norm(x))


class CustomWaveformEncoder(nn.Module):
    feature_dim = 256

    def __init__(self) -> None:
        super().__init__()
        channels = (64, 128, 192, self.feature_dim)
        kernels = (10, 8, 8, 8)
        strides = (5, 4, 4, 4)
        self.conv_kernels = kernels
        self.conv_strides = strides
        in_channels = 1
        self.conv_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        self.activation_layers = nn.ModuleList()
        for out_channels, kernel, stride in zip(
            channels, kernels, strides, strict=True
        ):
            self.conv_layers.append(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel,
                    stride=stride,
                    bias=False,
                )
            )
            self.norm_layers.append(nn.LayerNorm(out_channels))
            self.activation_layers.append(nn.GELU())
            in_channels = out_channels

        self.transformer_layers = nn.ModuleList(
            TransformerBlock() for _ in range(4)
        )
        self.output_norm = nn.LayerNorm(self.feature_dim)

    def _feature_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        for kernel, stride in zip(
            self.conv_kernels, self.conv_strides, strict=True
        ):
            lengths = torch.div(
                lengths - kernel,
                stride,
                rounding_mode="floor",
            ) + 1
        return lengths

    def _add_position_encoding(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.size(1), device=x.device, dtype=torch.float32)
        frequencies = torch.exp(
            torch.arange(0, self.feature_dim, 2, device=x.device, dtype=torch.float32)
            * (-math.log(10_000.0) / self.feature_dim)
        )
        angles = positions[:, None] * frequencies[None, :]
        encoding = torch.zeros(
            x.size(1), self.feature_dim, device=x.device, dtype=torch.float32
        )
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles.cos()
        return x + encoding.to(dtype=x.dtype).unsqueeze(0)

    def forward(
        self, waveform: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if waveform.ndim != 2:
            raise ValueError("Waveform input must have shape [batch, samples]")
        if attention_mask is not None and attention_mask.shape != waveform.shape:
            raise ValueError("attention_mask must match the waveform shape")

        x = waveform.unsqueeze(1)
        for conv, norm, activation in zip(
            self.conv_layers,
            self.norm_layers,
            self.activation_layers,
            strict=True,
        ):
            x = conv(x).transpose(1, 2)
            x = activation(norm(x)).transpose(1, 2)
        x = self._add_position_encoding(x.transpose(1, 2))

        feature_mask = None
        if attention_mask is not None:
            lengths = attention_mask.to(dtype=torch.long).sum(dim=1)
            feature_lengths = self._feature_lengths(lengths)
            if (feature_lengths < 1).any():
                raise ValueError(
                    "Every waveform must be long enough to produce an audio frame"
                )
            feature_mask = (
                torch.arange(x.size(1), device=x.device)[None, :]
                < feature_lengths[:, None]
            )

        padding_mask = ~feature_mask if feature_mask is not None else None
        for layer in self.transformer_layers:
            x = layer(x, padding_mask)
        x = self.output_norm(x)
        return x, feature_mask


class AudioEncoder(nn.Module):
    def __init__(self, model_name: str = "facebook/hubert-large-ls960-ft") -> None:
        super().__init__()
        if model_name == "custom":
            self.model = CustomWaveformEncoder()
            self.feature_dim = self.model.feature_dim
        else:
            self.model = HubertModel.from_pretrained(
                model_name, apply_spec_augment=False, layerdrop=0.0
            )
            self.feature_dim = self.model.config.hidden_size

    def freeze_backbone(self) -> None:
        for p in self.model.parameters():
            p.requires_grad = False

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(self.model, CustomWaveformEncoder):
            return self.model(x, attention_mask)

        hidden_states = self.model(x, attention_mask=attention_mask).last_hidden_state
        if attention_mask is None:
            return hidden_states, None

        feature_mask = self.model._get_feature_vector_attention_mask(
            hidden_states.size(1), cast(torch.LongTensor, attention_mask.long())
        )
        return hidden_states, feature_mask
