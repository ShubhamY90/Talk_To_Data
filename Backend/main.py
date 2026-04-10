# main.py
# FastAPI backend — all routes, CORS, and request/response models

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from query_engine import process_question, DF
from semantic_layer import METRICS, DIMENSIONS

load_dotenv()

app = FastAPI(
    title="Talk to Data API",
    description="NatWest Hackathon — Natural language interface over Superstore dataset",
    version="1.0.0"
)

# ── CORS (allow React frontend on any port during dev) ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request / Response models
# ─────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "Talk to Data API is running", "status": "ok"}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "dataset_rows": len(DF),
        "dataset_columns": list(DF.columns),
        "date_range": {
            "from": str(DF["Order Date"].min().date()),
            "to":   str(DF["Order Date"].max().date())
        }
    }


@app.get("/api/schema")
def get_schema():
    """Return dataset schema and metric definitions for the frontend info panel."""
    return {
        "columns": list(DF.columns),
        "dtypes":  {col: str(dtype) for col, dtype in DF.dtypes.items()},
        "shape":   {"rows": int(DF.shape[0]), "columns": int(DF.shape[1])},
        "metrics": {
            name: {"description": meta["description"], "column": meta["column"]}
            for name, meta in METRICS.items()
        },
        "dimensions": DIMENSIONS,
        "date_range": {
            "from": str(DF["Order Date"].min().date()),
            "to":   str(DF["Order Date"].max().date())
        }
    }


@app.post("/api/query")
def query(request: QueryRequest):
    """
    Main endpoint. Receives a natural language question,
    returns explanation + chart data + source citation.
    """
    if not request.question or len(request.question.strip()) < 3:
        raise HTTPException(status_code=400, detail="Question is too short.")
    if len(request.question) > 500:
        raise HTTPException(status_code=400, detail="Question is too long (max 500 chars).")

    result = process_question(request.question.strip())

    if not result["success"]:
        return JSONResponse(
            status_code=200,
            content={
                "success":      False,
                "question":     request.question,
                "query_type":   result.get("query_type", "unknown"),
                "explanation":  "",
                "chart":        None,
                "table":        [],
                "source":       {},
                "error":        result.get("error", "Unknown error occurred.")
            }
        )

    return {
        "success":     True,
        "question":    result["question"],
        "query_type":  result["query_type"],
        "explanation": result["explanation"],
        "chart":       result.get("chart"),
        "table":       result.get("table", []),
        "source":      result.get("source", {}),
        "error":       ""
    }


@app.get("/api/suggestions")
def get_suggestions():
    """Return example questions for each of the 4 use cases."""
    return {
        "suggestions": [
            {
                "type": "change", "label": "What Changed", "icon": "📉",
                "questions": [
                    "Why did profit drop last year?",
                    "What caused sales to change in the West region?",
                    "Which category saw the biggest decline recently?"
                ]
            },
            {
                "type": "compare", "label": "Compare", "icon": "⚖️",
                "questions": [
                    "West vs East region sales",
                    "Compare Furniture vs Technology profit",
                    "Consumer segment vs Corporate segment performance"
                ]
            },
            {
                "type": "breakdown", "label": "Breakdown", "icon": "🔍",
                "questions": [
                    "What makes up total sales?",
                    "Show me the breakdown of profit by category",
                    "Top 10 sub-categories by revenue"
                ]
            },
            {
                "type": "summarize", "label": "Summarize", "icon": "📋",
                "questions": [
                    "Give me a monthly summary of key metrics",
                    "Weekly overview of orders and profit",
                    "Summarize overall business performance"
                ]
            }
        ]
    }


@app.get("/api/quick-stats")
def quick_stats():
    """Return top-level KPIs for the dashboard header."""
    import numpy as np

    total_sales   = round(float(DF["Sales"].sum()), 2)
    total_profit  = round(float(DF["Profit"].sum()), 2)
    total_orders  = int(DF["Order ID"].nunique())
    profit_margin = round((total_profit / total_sales) * 100, 1)

    # MoM change for sales (last 2 months in dataset)
    df_tmp  = DF.copy()
    df_tmp["YearMonth"] = df_tmp["Order Date"].dt.to_period("M")
    monthly = df_tmp.groupby("YearMonth")["Sales"].sum().sort_index()

    if len(monthly) >= 2:
        last_month = float(monthly.iloc[-1])
        prev_month = float(monthly.iloc[-2])
        mom_change = round(((last_month - prev_month) / prev_month) * 100, 1) if prev_month else 0.0
    else:
        mom_change = 0.0

    return {
        "total_sales":      total_sales,
        "total_profit":     total_profit,
        "total_orders":     total_orders,
        "profit_margin":    profit_margin,
        "mom_sales_change": mom_change,
        "top_region":       str(DF.groupby("Region")["Sales"].sum().idxmax()),
        "top_category":     str(DF.groupby("Category")["Sales"].sum().idxmax()),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)