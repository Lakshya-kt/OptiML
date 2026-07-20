"""
Benchmark
---------
Everything needed to fill one row of the leaderboard for a given model.
"""
import os
import time
import tempfile
import torch
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader, device="cpu") -> dict:
    model.eval().to(device)
    correct, total = 0, 0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y.cpu().tolist())

    return {
        "accuracy": 100.0 * correct / max(total, 1),
        "precision": 100.0 * precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall": 100.0 * recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1": 100.0 * f1_score(all_labels, all_preds, average="macro", zero_division=0),
    }


def model_size_mb(model: nn.Module) -> float:
    """Measured by actually serializing the model, so quantized dtypes
    (int8) are reflected correctly - not just param_count * 4 bytes."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        torch.save(model.state_dict(), f.name)
        size = os.path.getsize(f.name) / (1024 * 1024)
    os.remove(f.name)
    return size


@torch.no_grad()
def measure_latency_ms(model: nn.Module, input_shape=(1, 3, 32, 32), device="cpu",
                        warmup: int = 10, iters: int = 50) -> float:
    model.eval().to(device)
    x = torch.randn(*input_shape).to(device)

    for _ in range(warmup):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return (elapsed / iters) * 1000.0


@torch.no_grad()
def measure_throughput(model: nn.Module, input_shape=(32, 3, 32, 32), device="cpu",
                        iters: int = 20) -> float:
    """Images/sec at a realistic batch size."""
    model.eval().to(device)
    x = torch.randn(*input_shape).to(device)
    batch = input_shape[0]

    for _ in range(5):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return (batch * iters) / elapsed


def measure_memory_mb(model: nn.Module, device="cuda") -> float:
    if device != "cuda" or not torch.cuda.is_available():
        return float("nan")
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(1, 3, 32, 32).to(device)
    model.to(device)(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def full_benchmark(model: nn.Module, loader, device="cpu") -> dict:
    acc = evaluate_accuracy(model, loader, device)
    row = {
        **acc,
        "size_mb": round(model_size_mb(model), 2),
        "latency_ms": round(measure_latency_ms(model, device=device), 2),
        "throughput_ips": round(measure_throughput(model, device=device), 1),
        "gpu_mem_mb": round(measure_memory_mb(model, device=device), 2),
    }
    return row
