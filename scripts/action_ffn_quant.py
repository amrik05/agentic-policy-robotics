"""Opt-in weight-only INT8 for the action expert feed-forward linears."""

import importlib.metadata
import os

import torch
from torch import nn


def quantize_action_ffns(expert, ffn_name):
    mode = os.environ.get("ACTION_FFN_QUANT", "none")
    if mode == "none":
        return {"action_ffn_quant": mode}
    if mode != "int8":
        raise ValueError(f"Unknown ACTION_FFN_QUANT mode: {mode}")

    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    def is_target(module, name):
        return isinstance(module, nn.Linear) and ffn_name in name.split(".")

    targets = [
        module for name, module in expert.named_modules() if is_target(module, name)
    ]
    if not targets:
        raise RuntimeError(f"No linear layers found under {ffn_name}")
    elements = sum(layer.weight.numel() for layer in targets)
    bytes_before = sum(layer.weight.nbytes for layer in targets)
    source_dtypes = sorted({str(layer.weight.dtype) for layer in targets})
    quantize_(expert, Int8WeightOnlyConfig(set_inductor_config=False), filter_fn=is_target)
    weights = [layer.weight for layer in targets]
    if any(getattr(getattr(weight, "qdata", None), "dtype", None) != torch.int8 for weight in weights):
        raise RuntimeError("TorchAO left at least one target weight unquantized")
    return {
        "action_ffn_quant": mode,
        "torchao_version": importlib.metadata.version("torchao"),
        "quantized_linears": len(targets),
        "quantized_weight_elements": elements,
        "original_target_weight_dtypes": source_dtypes,
        "original_target_weight_bytes": bytes_before,
        "packed_target_weight_bytes": sum(weight.qdata.nbytes + weight.scale.nbytes for weight in weights),
    }
