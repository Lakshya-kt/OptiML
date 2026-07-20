"""
run_pipeline.py
---------------
End-to-end: train a baseline, apply every compression method, benchmark
every variant, and produce a leaderboard + Pareto plots + recommendation.

Usage:
    python run_pipeline.py --model resnet18 --dataset cifar10 --epochs 5

On a laptop CPU this runs in a few minutes with epochs=1-2 (enough to get
real, honest numbers, just not fully converged accuracy). Use a GPU and
more epochs for numbers you'd want to publish.
"""
import argparse
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split

from models.model_zoo import get_model
from compression.pruning import unstructured_prune, structured_prune, adaptive_sensitivity_prune
from compression.quantization import dynamic_quantize, static_quantize
from compression.distillation import distill
from benchmark.metrics import full_benchmark
from visualization.leaderboard import build_leaderboard, print_leaderboard, save_leaderboard
from visualization.pareto import plot_pareto, recommend


def get_dataloaders(name: str, batch_size: int = 64):
    tfm = T.Compose([T.ToTensor()])
    if name == "cifar10":
        train = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=tfm)
        test = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=tfm)
    elif name == "cifar100":
        train = torchvision.datasets.CIFAR100("./data", train=True, download=True, transform=tfm)
        test = torchvision.datasets.CIFAR100("./data", train=False, download=True, transform=tfm)
    else:
        raise ValueError(f"Unknown dataset {name}")

    calib_size = min(500, len(train))
    calib, _ = random_split(train, [calib_size, len(train) - calib_size])

    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=batch_size),
            DataLoader(calib, batch_size=batch_size))


def train_baseline(model, train_loader, device, epochs=5, lr=1e-3):
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"  epoch {epoch+1}/{epochs} loss={total_loss/len(train_loader):.4f}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18", choices=[
        "resnet18", "resnet50", "mobilenet_v3_small", "efficientnet_b0", "vit_tiny"])
    ap.add_argument("--student", default="mobilenet_v3_small",
                     help="smaller model used as the distillation student")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    num_classes = 100 if args.dataset == "cifar100" else 10
    train_loader, test_loader, calib_loader = get_dataloaders(args.dataset)

    print(f"\n=== Training baseline: {args.model} on {args.dataset} ({args.device}) ===")
    baseline = get_model(args.model, num_classes)
    baseline = train_baseline(baseline, train_loader, args.device, epochs=args.epochs)

    results = []
    print("\n=== Benchmarking baseline ===")
    row = full_benchmark(baseline, test_loader, device="cpu")
    results.append({"name": "Original", **row})

    print("=== Unstructured pruning (30%) ===")
    pruned = unstructured_prune(baseline, amount=0.3)
    results.append({"name": "Pruned (unstructured)", **full_benchmark(pruned, test_loader, device="cpu")})

    print("=== Structured pruning (30%) ===")
    struct_pruned = structured_prune(baseline, amount=0.3)
    results.append({"name": "Pruned (structured)", **full_benchmark(struct_pruned, test_loader, device="cpu")})

    print("=== Adaptive sensitivity-aware pruning ===")
    crit = nn.CrossEntropyLoss()
    adaptive = adaptive_sensitivity_prune(baseline, test_loader, crit, "cpu", target_avg_amount=0.3)
    results.append({"name": "Pruned (adaptive)", **full_benchmark(adaptive, test_loader, device="cpu")})

    print("=== Dynamic INT8 quantization ===")
    dq = dynamic_quantize(baseline)
    results.append({"name": "INT8 (dynamic)", **full_benchmark(dq, test_loader, device="cpu")})

    print("=== Static INT8 quantization ===")
    sq = static_quantize(baseline, calib_loader, device="cpu")
    results.append({"name": "INT8 (static)", **full_benchmark(sq, test_loader, device="cpu")})

    print(f"=== Knowledge distillation -> {args.student} ===")
    student = get_model(args.student, num_classes)
    distilled = distill(baseline, student, train_loader, args.device, epochs=max(args.epochs, 3))
    results.append({"name": "Distilled", **full_benchmark(distilled, test_loader, device="cpu")})

    df = build_leaderboard(results)
    print("\n=== Leaderboard ===")
    print_leaderboard(df)
    save_leaderboard(df, "reports/leaderboard.csv")

    plot_pareto(df, x_col="size_mb", y_col="accuracy", save_path="reports/pareto_accuracy_vs_size.png")
    plot_pareto(df, x_col="latency_ms", y_col="accuracy", save_path="reports/pareto_accuracy_vs_latency.png")

    print("\n=== Recommendations ===")
    for priority in ["mobile", "accuracy", "smallest", "balanced"]:
        print(recommend(df, priority))


if __name__ == "__main__":
    main()
