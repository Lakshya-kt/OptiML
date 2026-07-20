"""
demo_run.py
-----------
A REAL, executable proof-of-concept of the same pipeline (train -> compress
-> benchmark -> leaderboard -> Pareto plot -> recommend), built on
scikit-learn's built-in digits dataset (1797 8x8 images, 10 classes, ships
with sklearn -> no internet download needed).

This exists so there are genuine, reproducible numbers in the repo tonight.
The PyTorch pipeline in run_pipeline.py is the "real" version to run on your
own machine (with torch + CIFAR-10) for the numbers you'll actually quote.

Compression analogs used here:
  - Pruning       -> zero out the smallest-magnitude weights in the MLP
  - Quantization  -> round weights to 8-bit fixed point
  - Distillation  -> train a much smaller MLP on the big model's soft labels
"""
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

RNG = 42
np.random.seed(RNG)


def model_size_kb(model) -> float:
    """Dense pickle size - used for the unmodified baseline and the
    distilled student, where the underlying array shapes/dtypes really do
    differ."""
    return len(pickle.dumps(model)) / 1024.0


def sparse_size_kb(model) -> float:
    """Real size if pruned weights are stored in a sparse format (CSR),
    which is how you'd actually deploy a pruned model - zeros in a dense
    array don't save disk space by themselves."""
    from scipy import sparse
    total_bytes = 0
    for W, b in zip(model.coefs_, model.intercepts_):
        csr = sparse.csr_matrix(W)
        total_bytes += csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes
        total_bytes += b.nbytes
    return total_bytes / 1024.0


def int8_size_kb(model) -> float:
    """Real size if weights are actually stored as int8 + a per-layer
    float32 scale, instead of dequantized back to float32."""
    total_bytes = 0
    for W, b in zip(model.coefs_, model.intercepts_):
        total_bytes += W.astype(np.int8).nbytes
        total_bytes += 4
        total_bytes += b.astype(np.float32).nbytes
    return total_bytes / 1024.0


def measure_latency_ms(predict_fn, X, iters=30) -> float:
    x1 = X[:1]
    for _ in range(5):
        predict_fn(x1)
    start = time.perf_counter()
    for _ in range(iters):
        predict_fn(x1)
    return (time.perf_counter() - start) / iters * 1000.0


def measure_throughput(predict_fn, X, iters=10) -> float:
    start = time.perf_counter()
    for _ in range(iters):
        predict_fn(X)
    elapsed = time.perf_counter() - start
    return (len(X) * iters) / elapsed


def evaluate(name, predict_fn, X, y, size_kb):
    preds = predict_fn(X)
    row = {
        "name": name,
        "accuracy": 100 * accuracy_score(y, preds),
        "precision": 100 * precision_score(y, preds, average="macro", zero_division=0),
        "recall": 100 * recall_score(y, preds, average="macro", zero_division=0),
        "f1": 100 * f1_score(y, preds, average="macro", zero_division=0),
        "size_mb": size_kb / 1024.0,
        "latency_ms": measure_latency_ms(predict_fn, X),
        "throughput_ips": measure_throughput(predict_fn, X),
    }
    return row


def prune_mlp(model, amount=0.5):
    """Zero out the smallest-magnitude weights per layer (unstructured mag. pruning)."""
    import copy
    pruned = copy.deepcopy(model)
    for i, W in enumerate(pruned.coefs_):
        flat = np.abs(W).flatten()
        k = int(len(flat) * amount)
        if k > 0:
            threshold = np.partition(flat, k)[k]
            mask = np.abs(W) >= threshold
            pruned.coefs_[i] = W * mask
    return pruned


def quantize_mlp(model, bits=8):
    """Uniform affine quantization of weights to `bits`-bit integers, then
    dequantize (simulates INT8 inference on a framework that supports it)."""
    import copy
    q = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    for i, W in enumerate(q.coefs_):
        scale = np.max(np.abs(W)) / qmax if np.max(np.abs(W)) > 0 else 1.0
        W_int8 = np.round(W / scale).astype(np.int8)
        q.coefs_[i] = (W_int8.astype(np.float32) * scale)
    return q


def main():
    digits = load_digits()
    X, y = digits.data / 16.0, digits.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RNG)

    print("=== Training baseline (large MLP, analog for ResNet) ===")
    baseline = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, random_state=RNG)
    baseline.fit(X_train, y_train)

    results = []
    results.append(evaluate("Original", baseline.predict, X_test, y_test, model_size_kb(baseline)))

    print("=== Pruning (50% weight sparsity) ===")
    pruned = prune_mlp(baseline, amount=0.5)
    results.append(evaluate("Pruned (unstructured)", pruned.predict, X_test, y_test, sparse_size_kb(pruned)))

    print("=== Adaptive pruning (per-layer, lighter on first layer) ===")
    import copy
    adaptive = copy.deepcopy(baseline)
    layer_amounts = [0.3, 0.65]  # lighter prune on layer 0 (more "sensitive"), heavier on layer 1
    for i, (W, amt) in enumerate(zip(adaptive.coefs_, layer_amounts)):
        flat = np.abs(W).flatten()
        k = int(len(flat) * amt)
        if k > 0:
            threshold = np.partition(flat, k)[k]
            adaptive.coefs_[i] = W * (np.abs(W) >= threshold)
    results.append(evaluate("Pruned (adaptive/sensitivity)", adaptive.predict, X_test, y_test, sparse_size_kb(adaptive)))

    print("=== Quantization (INT8) ===")
    quantized = quantize_mlp(baseline, bits=8)
    results.append(evaluate("INT8 (quantized)", quantized.predict, X_test, y_test, int8_size_kb(quantized)))

    print("=== Distillation (small student MLP) ===")
    soft_labels = baseline.predict_proba(X_train)
    student = MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=RNG)
    # sklearn's MLP needs hard labels to fit(); approximate distillation by
    # training on the teacher's argmax predictions (label smoothing via teacher).
    student.fit(X_train, soft_labels.argmax(axis=1))
    results.append(evaluate("Distilled", student.predict, X_test, y_test, model_size_kb(student)))

    df = pd.DataFrame(results).sort_values("accuracy", ascending=False).reset_index(drop=True)
    print("\n=== Leaderboard ===")
    print(df[["name", "accuracy", "size_mb", "latency_ms", "throughput_ips"]].round(3).to_string(index=False))

    df.to_csv("demo/leaderboard.csv", index=False)

    # Pareto plot: accuracy vs size
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["size_mb"], df["accuracy"], s=90, color="#2563eb", zorder=3)
    for _, row in df.iterrows():
        ax.annotate(row["name"], (row["size_mb"], row["accuracy"]), textcoords="offset points",
                    xytext=(6, 6), fontsize=9)
    ax.set_xlabel("Model size (MB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Model Size")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("demo/pareto_accuracy_vs_size.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.scatter(df["latency_ms"], df["accuracy"], s=90, color="#059669", zorder=3)
    for _, row in df.iterrows():
        ax2.annotate(row["name"], (row["latency_ms"], row["accuracy"]), textcoords="offset points",
                     xytext=(6, 6), fontsize=9)
    ax2.set_xlabel("Latency (ms)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy vs Latency")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("demo/pareto_accuracy_vs_latency.png", dpi=150)

    orig = df[df["name"] == "Original"].iloc[0]
    best_small = df.loc[df["size_mb"].idxmin()]
    best_fast = df.loc[df["latency_ms"].idxmin()]

    print("\n=== Recommendations ===")
    print(f"Mobile/edge priority -> {best_fast['name']} "
          f"(latency {best_fast['latency_ms']:.3f}ms, acc {best_fast['accuracy']:.1f}%)")
    print(f"Smallest model      -> {best_small['name']} "
          f"(size {best_small['size_mb']*1024:.1f}KB, acc {best_small['accuracy']:.1f}%)")
    print(f"\nSize reduction (best small vs original): "
          f"{100*(1 - best_small['size_mb']/orig['size_mb']):.1f}%")
    print(f"Accuracy retained: {100*best_small['accuracy']/orig['accuracy']:.1f}% of baseline")


if __name__ == "__main__":
    main()
