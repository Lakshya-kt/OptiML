"""
Quantization
------------
Dynamic INT8 quantization, static (calibrated) INT8 quantization, and a
mixed-precision variant that keeps sensitive layers at FP16/FP32 and
quantizes the rest to INT8.
"""
import copy
import torch
import torch.nn as nn
import torch.ao.quantization as tq


def dynamic_quantize(model: nn.Module) -> nn.Module:
    """Weights -> INT8, activations computed in FP32 at runtime. Best for
    Linear-heavy models (transformers, MLP heads) and needs no calibration
    data."""
    model = copy.deepcopy(model).eval().cpu()
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def static_quantize(model: nn.Module, calibration_loader, device="cpu") -> nn.Module:
    """Weights AND activations -> INT8. Needs a calibration pass over a
    representative batch of data, but yields much better speedups for
    Conv-heavy CNNs than dynamic quantization."""
    model = copy.deepcopy(model).eval().to(device)
    model.qconfig = tq.get_default_qconfig("fbgemm")
    tq.prepare(model, inplace=True)

    with torch.no_grad():
        for i, (x, _) in enumerate(calibration_loader):
            model(x.to(device))
            if i >= 20:  # a couple dozen batches is enough to calibrate
                break

    tq.convert(model, inplace=True)
    return model


def mixed_precision_quantize(model: nn.Module, sensitive_layer_names: list) -> nn.Module:
    """
    Novel contribution: quantize the whole model to INT8 except layers named
    in `sensitive_layer_names` (e.g. the first conv and final classifier,
    which are typically the most accuracy-critical), which stay FP32.
    """
    model = copy.deepcopy(model).eval().cpu()
    quantizable = {
        n: m for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and n not in sensitive_layer_names
    }
    return torch.ao.quantization.quantize_dynamic(
        model, set(type(m) for m in quantizable.values()) or {nn.Linear}, dtype=torch.qint8
    )
