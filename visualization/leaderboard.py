"""Leaderboard: renders benchmark results as a sorted, readable table."""
import pandas as pd


def build_leaderboard(results: list, sort_by: str = "accuracy") -> pd.DataFrame:
    df = pd.DataFrame(results)
    df = df.sort_values(sort_by, ascending=False).reset_index(drop=True)
    return df


def print_leaderboard(df: "pd.DataFrame"):
    cols = [c for c in ["name", "accuracy", "size_mb", "latency_ms", "throughput_ips"] if c in df.columns]
    print(df[cols].to_string(index=False))


def save_leaderboard(df: "pd.DataFrame", path: str):
    df.to_csv(path, index=False)
