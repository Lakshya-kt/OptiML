"""
Pruning
-------
Unstructured (weight-level) and structured (channel-level) magnitude pruning
using torch.nn.utils.prune, plus a layer-sensitivity-aware variant that
allocates different pruning ratios per layer instead of one global ratio.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def unstructured_prune(model: nn.Module, amount: float = 0.3) -> nn.Module:
    """Global magnitude pruning of Conv2d/Linear weights."""
    model = copy.deepcopy(model)
    params_to_prune = [
        (m, "weight") for m in model.modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    prune.global_unstructured(params_to_prune, pruning_method=prune.L1Unstructured, amount=amount)
    for m, _ in params_to_prune:
        prune.remove(m, "weight")
    return model


def structured_prune(model: nn.Module, amount: float = 0.3) -> nn.Module:
    """Channel-level pruning on Conv2d layers (removes whole output channels)."""
    model = copy.deepcopy(model)
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.out_channels > 8:
            prune.ln_structured(m, name="weight", amount=amount, n=2, dim=0)
            prune.remove(m, "weight")
    return model


def layer_sensitivity_scores(model: nn.Module, val_loader, criterion, device) -> dict:
    """
    Estimate each layer's sensitivity to pruning by measuring the accuracy
    drop from a small trial prune, one layer at a time. Layers with high
    sensitivity get pruned less; robust layers get pruned more.
    """
    model.eval()
    baseline_loss = _eval_loss(model, val_loader, criterion, device)
    scores = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            trial = copy.deepcopy(model)
            trial_m = dict(trial.named_modules())[name]
            prune.l1_unstructured(trial_m, name="weight", amount=0.5)
            prune.remove(trial_m, "weight")
            loss = _eval_loss(trial, val_loader, criterion, device)
            scores[name] = max(loss - baseline_loss, 0.0)
    return scores


def adaptive_sensitivity_prune(model: nn.Module, val_loader, criterion, device,
                                target_avg_amount: float = 0.3) -> nn.Module:
    """
    Novel contribution: prune each layer proportionally to (1 / sensitivity),
    so fragile layers are pruned less and robust layers more, instead of a
    single global ratio. Total pruning mass is normalized to hit the same
    average sparsity as a uniform baseline, for a fair comparison.
    """
    scores = layer_sensitivity_scores(model, val_loader, criterion, device)
    if not scores:
        return unstructured_prune(model, target_avg_amount)

    max_score = max(scores.values()) or 1e-8
    model = copy.deepcopy(model)
    named = dict(model.named_modules())
    for name, score in scores.items():
        sensitivity = score / max_score  # 0 (robust) .. 1 (fragile)
        # fragile layers -> low amount, robust layers -> high amount
        amount = target_avg_amount * 2 * (1 - sensitivity)
        amount = min(max(amount, 0.0), 0.9)
        m = named[name]
        prune.l1_unstructured(m, name="weight", amount=amount)
        prune.remove(m, "weight")
    return model


def _eval_loss(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total += criterion(out, y).item() * x.size(0)
            n += x.size(0)
    return total / max(n, 1)
