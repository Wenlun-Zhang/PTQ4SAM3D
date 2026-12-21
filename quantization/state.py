from __future__ import annotations

import torch.nn as nn

from .fake_quant import QuantizeBase


def _iter_quantizers(model, quantizer_type: str = "fake_quant"):
    if model is None:
        return
    if isinstance(model, dict):
        for key, value in model.items():
            for name, module in _iter_quantizers(value, quantizer_type):
                yield f"{key}.{name}" if name else str(key), module
        return
    if isinstance(model, (list, tuple)):
        for index, value in enumerate(model):
            for name, module in _iter_quantizers(value, quantizer_type):
                yield f"{index}.{name}" if name else str(index), module
        return
    if not isinstance(model, nn.Module):
        return
    for name, module in model.named_modules():
        if isinstance(module, QuantizeBase) and quantizer_type in name:
            yield name, module


def enable_calibration_woquantization(model, quantizer_type: str = "fake_quant") -> None:
    for _, module in _iter_quantizers(model, quantizer_type):
        module.enable_observer()
        module.disable_fake_quant()


def enable_calibration(model, quantizer_type: str = "fake_quant") -> None:
    enable_calibration_woquantization(model, quantizer_type)


def enable_quantization(model, quantizer_type: str = "fake_quant") -> None:
    for _, module in _iter_quantizers(model, quantizer_type):
        module.disable_observer()
        module.enable_fake_quant()


def disable_all(model) -> None:
    for _, module in _iter_quantizers(model, quantizer_type=""):
        module.disable_observer()
        module.disable_fake_quant()
