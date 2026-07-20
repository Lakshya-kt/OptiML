"""
Pareto frontier plots + a rule-based recommendation engine.
Rather than declaring one method 'best', this shows the accuracy/cost
trade-off directly and lets the priority (mobile / accuracy / size) decide.
"""
import matplotlib.pyplot as plt


def _is_pareto_efficient(costs):
    """costs: array of shape (n, 2), lower is better on both axes."""
    is_efficient = [True] * len(costs)
    for i, c in enumerate(costs):
        for j, other in enumerate(costs):
            if j != i and other[0] <= c[0] and other[1] <= c[1] and (other[0] < c[0] or other[1] < c[1]):
                is_efficient[i] = False
                break
    return is_efficient


def plot_pareto(df, x_col: str, y_col: str, label_col: str = "name",
                 title: str = None, save_path: str = None):
    """
    y_col is treated as 'higher is better' (e.g. accuracy) and x_col as
    'lower is better' (e.g. size, latency), matching how these trade-offs
    are normally discussed.
    """
    costs = df[[x_col, y_col]].copy()
    costs[y_col] = -costs[y_col]  # flip so "lower is better" on both axes
    efficient = _is_pareto_efficient(costs.values)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df[x_col], df[y_col], c=["#2563eb" if e else "#94a3b8" for e in efficient], s=80, zorder=3)

    frontier = df[efficient].sort_values(x_col)
    ax.plot(frontier[x_col], frontier[y_col], "--", color="#2563eb", alpha=0.6, zorder=2)

    for _, row in df.iterrows():
        ax.annotate(row[label_col], (row[x_col], row[y_col]), textcoords="offset points",
                    xytext=(6, 6), fontsize=9)

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title or f"{y_col} vs {x_col} (blue = Pareto frontier)")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def recommend(df, priority: str) -> str:
    """
    priority: one of 'mobile', 'accuracy', 'smallest', 'balanced'
    """
    if priority == "mobile":
        row = df.loc[df["latency_ms"].idxmin()]
    elif priority == "accuracy":
        row = df.loc[df["accuracy"].idxmax()]
    elif priority == "smallest":
        row = df.loc[df["size_mb"].idxmin()]
    else:  # balanced: normalized score across accuracy, size, latency
        norm = df.copy()
        for col, invert in [("accuracy", False), ("size_mb", True), ("latency_ms", True)]:
            span = norm[col].max() - norm[col].min() or 1
            norm[col + "_n"] = (norm[col] - norm[col].min()) / span
            if invert:
                norm[col + "_n"] = 1 - norm[col + "_n"]
        norm["score"] = norm[["accuracy_n", "size_mb_n", "latency_ms_n"]].mean(axis=1)
        row = norm.loc[norm["score"].idxmax()]

    return (f"For priority='{priority}': use **{row['name']}** "
            f"(accuracy={row['accuracy']:.1f}%, size={row['size_mb']:.1f}MB, "
            f"latency={row['latency_ms']:.1f}ms)")
