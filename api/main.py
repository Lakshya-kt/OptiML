"""
FastAPI service - run with: uvicorn api.main:app --reload
Exposes the leaderboard and recommendation engine over HTTP.
"""
import pandas as pd
from fastapi import FastAPI, HTTPException
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from visualization.pareto import recommend

app = FastAPI(title="OptiML API")


@app.get("/leaderboard")
def leaderboard():
    try:
        df = pd.read_csv("reports/leaderboard.csv")
    except FileNotFoundError:
        raise HTTPException(404, "No results yet - run run_pipeline.py first")
    return df.to_dict(orient="records")


@app.get("/recommend/{priority}")
def get_recommendation(priority: str):
    if priority not in {"mobile", "accuracy", "smallest", "balanced"}:
        raise HTTPException(400, "priority must be one of mobile/accuracy/smallest/balanced")
    try:
        df = pd.read_csv("reports/leaderboard.csv")
    except FileNotFoundError:
        raise HTTPException(404, "No results yet - run run_pipeline.py first")
    return {"recommendation": recommend(df, priority)}
