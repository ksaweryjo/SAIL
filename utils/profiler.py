from typing import TypeAlias

import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis

TensorDict: TypeAlias = dict[str, torch.Tensor]
InputValue: TypeAlias = torch.Tensor | TensorDict | None
ModelInput: TypeAlias = torch.Tensor | TensorDict | tuple[InputValue, ...]
ModelArguments: TypeAlias = tuple[torch.Tensor | TensorDict, ...]


def _slice_input(value: InputValue) -> InputValue:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            raise ValueError("Sample input tensors must have a batch dimension")
        return value[:1]
    return {key: tensor[:1] for key, tensor in value.items()}


def _model_inputs(sample_input: ModelInput) -> ModelArguments:
    if isinstance(sample_input, torch.Tensor):
        return (sample_input[:1],)
    if isinstance(sample_input, dict):
        return ({key: tensor[:1] for key, tensor in sample_input.items()},)
    if isinstance(sample_input, tuple):
        inputs = tuple(
            sliced
            for value in sample_input
            if (sliced := _slice_input(value)) is not None
        )
        if not inputs:
            raise ValueError("Sample input tuple must contain at least one argument")
        return inputs
    raise TypeError(f"Unsupported input type: {type(sample_input)}")


class _DictInputAdapter(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        input_specs: tuple[tuple[str, ...] | None, ...],
    ) -> None:
        super().__init__()
        self.model = model
        self.input_specs = input_specs

    def forward(
        self, *inputs: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        tensor_inputs = iter(inputs)
        arguments = []
        for keys in self.input_specs:
            if keys is None:
                arguments.append(next(tensor_inputs))
            else:
                arguments.append({key: next(tensor_inputs) for key in keys})
        return self.model(*arguments)


def _move_input(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: tensor.to(device) for key, tensor in value.items()}
    return value


def model_stats(model: nn.Module, use_bf16: bool = False) -> dict[str, float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    frozen = total - trainable

    bytes_per_param = 2 if use_bf16 else 4
    param_mb = total * bytes_per_param / 1024**2

    return {
        "total_param_M": total / 1e6,
        "trainable_param_M": trainable / 1e6,
        "frozen_param_M": frozen / 1e6,
        "param_size_MB": param_mb,
        "precision": 16.0 if use_bf16 else 32.0,
    }


def flop_stats(model: nn.Module, sample_input: ModelInput) -> dict[str, float]:
    training_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        arguments = _model_inputs(sample_input)
        if any(isinstance(argument, dict) for argument in arguments):
            input_specs = tuple(
                tuple(argument) if isinstance(argument, dict) else None
                for argument in arguments
            )
            inputs = tuple(
                tensor
                for argument in arguments
                for tensor in (
                    argument.values() if isinstance(argument, dict) else (argument,)
                )
            )
            flop_model = _DictInputAdapter(model, input_specs)
        else:
            inputs = tuple(
                argument
                for argument in arguments
                if isinstance(argument, torch.Tensor)
            )
            flop_model = model
        flops = FlopCountAnalysis(flop_model, inputs)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        return {"flops_G": flops.total() / 1e9}
    finally:
        for module, training in training_modes:
            module.training = training


def vram_stats(
    model: nn.Module,
    device: torch.device,
    sample_input: ModelInput,
    use_bf16: bool = False,
) -> dict[str, float]:
    if device.type != "cuda":
        return {}

    tensors = list(model.parameters()) + list(model.buffers())
    original_device = tensors[0].device if tensors else torch.device("cpu")
    original_dtype = next(
        (tensor.dtype for tensor in tensors if tensor.is_floating_point()),
        torch.float32,
    )
    training_modes = [(module, module.training) for module in model.modules()]
    stats: dict[str, float] = {}

    try:
        model.eval()
        model.to(device)
        if use_bf16:
            model.bfloat16()
        torch.cuda.reset_peak_memory_stats(device)
        stats["vram_model_MB"] = torch.cuda.memory_allocated(device) / 1024**2

        torch.cuda.reset_peak_memory_stats(device)
        inputs = tuple(_move_input(value, device) for value in _model_inputs(sample_input))
        with torch.no_grad(), torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            model(*inputs)

        torch.cuda.synchronize(device)
        stats["vram_forward_peak_MB"] = (
            torch.cuda.max_memory_allocated(device) / 1024**2
        )
        return stats
    finally:
        model.to(device=original_device, dtype=original_dtype)
        for module, training in training_modes:
            module.training = training


def print_stats(name: str, stats: dict[str, float]) -> None:
    print(f"\n{'=' * 55}")
    print(f"  {name}")
    print(f"{'=' * 55}")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key:<30} {value:.2f}")
        else:
            print(f"  {key:<30} {value}")
