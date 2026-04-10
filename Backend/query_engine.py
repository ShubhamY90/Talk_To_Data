# query_engine.py
import os
import re
import hashlib
import pandas as pd
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
from semantic_layer import (
    detect_query_type,
    get_source_for_columns,
    METRICS,
    DIMENSIONS,
    TIME_COLUMN
)

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")   # lighter model, same free tier

# ─────────────────────────────────────────────
# In-memory cache  (survives for the server lifetime)
# ─────────────────────────────────────────────
_CACHE: dict = {}

def _cache_key(question: str) -> str:
    return hashlib.md5(question.strip().lower().encode()).hexdigest()


# ─────────────────────────────────────────────
# Load dataset ONCE
# ─────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "superstore.csv")

def load_dataframe() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=False)
    df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  dayfirst=False)
    for col in ["Sales", "Profit", "Quantity", "Discount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

DF = load_dataframe()


# ─────────────────────────────────────────────
# Dynamic schema builder  (works with any CSV)
# ─────────────────────────────────────────────
def build_schema(df: pd.DataFrame) -> str:
    lines = [f"Shape: {df.shape[0]} rows × {df.shape[1]} columns",
             "Columns and dtypes:"]
    for col, dtype in df.dtypes.items():
        lines.append(f"  {col}: {dtype}")

    lines.append("Sample categorical values (up to 6 per column):")
    for col in df.select_dtypes(include="object").columns[:8]:
        vals = df[col].dropna().unique()[:6].tolist()
        lines.append(f"  {col}: {vals}")

    for col in df.select_dtypes(include="datetime").columns:
        lines.append(f"  {col} range: {df[col].min().date()} → {df[col].max().date()}")

    return "\n".join(lines)

SCHEMA = build_schema(DF)   # built once at startup


# ─────────────────────────────────────────────
# Relevant-metric selector  (avoids dumping ALL metrics every time)
# ─────────────────────────────────────────────
def get_relevant_metrics(question: str) -> str:
    q = question.lower()
    lines = []
    for name, meta in METRICS.items():
        if name in q or meta["column"].lower() in q:
            lines.append(
                f"  {name}: column='{meta['column']}', agg={meta['aggregation']}"
                f" — {meta['description']}"
            )
    # Always include at least sales + profit as fallback
    if not lines:
        for name in ("sales", "profit"):
            m = METRICS[name]
            lines.append(f"  {name}: column='{m['column']}', agg={m['aggregation']} — {m['description']}")
    return "\n".join(lines)


# ─────────────────────────────────────────────
# SINGLE combined prompt  (replaces two separate Gemini calls)
# ─────────────────────────────────────────────
TYPE_INSTRUCTIONS = {
    "change": (
        "Compare the most recent year vs the previous year (or month vs previous month). "
        "Group by the most relevant dimension. Compute delta and pct_change. "
        "Return a DataFrame: dimension | current_value | previous_value | change | pct_change."
    ),
    "compare": (
        "Identify the two entities. Compute the key metric for each across the full date range. "
        "Return a DataFrame with both entities labeled plus a pct_difference column."
    ),
    "breakdown": (
        "Disaggregate the main metric by the most relevant dimension. "
        "Compute each group's value and its pct_of_total. Sort descending. "
        "Return a DataFrame limited to 10 rows."
    ),
    "summarize": (
        "Compute Sales, Profit, unique Orders, Quantity for the most recent period vs prior period. "
        "Return a dict with keys: metrics (dict of name→value), changes (dict of name→pct_change), "
        "top_performer (string), anomaly (string or None)."
    ),
}

def build_combined_prompt(question: str, query_type: str) -> str:
    return f"""You are a Python data analyst AND business explainer.
A pandas DataFrame `df` is already in memory. `pd` and `np` are pre-imported — write NO import statements.

SCHEMA:
{SCHEMA}

RELEVANT METRICS:
{get_relevant_metrics(question)}

TIME COLUMN: '{TIME_COLUMN}' — already datetime, do NOT call pd.to_datetime() on it.
DIMENSION COLUMNS: {list(DIMENSIONS.keys())}

QUERY TYPE: {query_type.upper()}
INSTRUCTION: {TYPE_INSTRUCTIONS.get(query_type, TYPE_INSTRUCTIONS["breakdown"])}

USER QUESTION: "{question}"

RULES:
1. Store the final result in a variable called `result`.
2. No import statements. No markdown fences. No explanatory text inside the code block.
3. DataFrame results: max 15 rows (.head(15)). Never expose Customer Name / Customer ID / Postal Code.
4. Replace inf/-inf with 0: .replace([float('inf'), float('-inf')], 0)
5. Sort by absolute change using: tmp['_abs'] = tmp['col'].abs(); result = tmp.sort_values('_abs', ascending=False).drop(columns='_abs')

OUTPUT FORMAT — use EXACTLY these two delimiters, nothing else:
<CODE>
...python code here...
</CODE>
<EXPLANATION>
2-3 sentence plain-English summary of the result for a non-technical executive.
State the most important number first. End with: Source: superstore.csv — columns: <list the columns used>
</EXPLANATION>"""


# ─────────────────────────────────────────────
# Response parser
# ─────────────────────────────────────────────
def parse_combined_response(text: str) -> tuple[str, str]:
    """Extract code and explanation from the single Gemini response."""
    code, explanation = "", ""

    code_match = re.search(r"<CODE>(.*?)</CODE>", text, re.DOTALL)
    if code_match:
        code = code_match.group(1).strip()

    exp_match = re.search(r"<EXPLANATION>(.*?)(?:</EXPLANATION>|$)", text, re.DOTALL)
    if exp_match:
        explanation = exp_match.group(1).strip()
    else:
        # Fallback: anything after </CODE>
        parts = text.split("</CODE>")
        if len(parts) > 1:
            explanation = parts[1].strip()

    return code, explanation


# ─────────────────────────────────────────────
# Code sanitiser
# ─────────────────────────────────────────────
def sanitize_code(code: str) -> str:
    code = re.sub(r"```(?:python)?", "", code).replace("```", "")
    clean = [
        line for line in code.splitlines()
        if not line.strip().startswith(("import ", "from "))
    ]
    return "\n".join(clean).strip()


# ─────────────────────────────────────────────
# Safe executor
# ─────────────────────────────────────────────
def safe_execute(code: str) -> tuple:
    code = sanitize_code(code)
    exec_globals = {
        "df": DF.copy(), "pd": pd, "np": np,
        "__builtins__": {
            "len": len, "range": range, "enumerate": enumerate,
            "zip": zip, "map": map, "filter": filter,
            "list": list, "dict": dict, "set": set, "tuple": tuple,
            "str": str, "int": int, "float": float, "bool": bool,
            "round": round, "abs": abs, "min": min, "max": max,
            "sum": sum, "sorted": sorted, "print": print,
            "isinstance": isinstance, "type": type,
        }
    }
    try:
        exec(compile(code, "<generated>", "exec"), exec_globals)
    except Exception as e:
        return None, [], f"Execution error: {e}\n\nCode:\n{code}"

    result = exec_globals.get("result")
    if result is None:
        return None, [], "Code ran but `result` was never set."

    columns_used = extract_columns_from_code(code)
    return result, columns_used, None


def extract_columns_from_code(code: str) -> list:
    sensitive = {"Customer Name", "Customer ID", "Postal Code", "Row ID"}
    return [c for c in DF.columns if c in code and c not in sensitive]


# ─────────────────────────────────────────────
# Chart builder  (unchanged)
# ─────────────────────────────────────────────
def build_chart_data(result, query_type: str) -> dict:
    try:
        if isinstance(result, dict):
            metrics = result.get("metrics", {})
            return {"type": "bar", "labels": list(metrics.keys()),
                    "values": list(metrics.values()), "title": "Key Metrics Summary"}

        if not isinstance(result, pd.DataFrame) or result.empty:
            return None

        label_col    = result.columns[0]
        numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return None

        value_col  = numeric_cols[0]
        chart_type = "bar"
        if query_type == "change":
            value_col = "pct_change" if "pct_change" in result.columns else numeric_cols[0]
        elif query_type == "breakdown":
            chart_type = "pie" if len(result) <= 6 else "bar"

        values = result[value_col].replace([np.inf, -np.inf], np.nan).fillna(0).round(2).tolist()
        labels = result[label_col].astype(str).tolist()
        series = []
        if query_type == "compare" and len(numeric_cols) >= 2:
            for nc in numeric_cols[:3]:
                series.append({
                    "name": nc,
                    "values": result[nc].replace([np.inf, -np.inf], np.nan).fillna(0).round(2).tolist()
                })
        return {"type": chart_type, "labels": labels, "values": values,
                "value_label": value_col, "title": f"{value_col} by {label_col}",
                "series": series or None}
    except Exception:
        return None


# ─────────────────────────────────────────────
# Serialisers  (unchanged)
# ─────────────────────────────────────────────
def serialize_result(result) -> str:
    if isinstance(result, pd.DataFrame):
        return result.to_string(index=False, max_rows=15)
    elif isinstance(result, dict):
        return str(result)
    elif isinstance(result, pd.Series):
        return result.to_string()
    return str(result)

def result_to_table(result) -> list:
    if isinstance(result, pd.DataFrame):
        df_clean = result.copy()
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            df_clean[col] = df_clean[col].round(2)
        return df_clean.fillna("").to_dict(orient="records")
    return []


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────
def process_question(question: str) -> dict:
    # ── Cache check ──
    key = _cache_key(question)
    if key in _CACHE:
        return {**_CACHE[key], "cached": True}

    query_type = detect_query_type(question)

    # ── Single Gemini call ──
    try:
        prompt   = build_combined_prompt(question, query_type)
        response = model.generate_content(prompt)
        raw_text = response.text.strip()
    except Exception as e:
        return {"success": False, "error": f"Gemini call failed: {e}", "query_type": query_type}

    generated_code, explanation = parse_combined_response(raw_text)

    if not generated_code:
        return {"success": False, "error": "Gemini returned no code block.", "query_type": query_type}

    # ── Execute ──
    result, columns_used, exec_error = safe_execute(generated_code)

    if exec_error:
        # One retry — append the error, ask for a simpler fix
        try:
            retry_prompt = (
                prompt
                + f"\n\nPrevious code failed:\n{exec_error}\n"
                "Fix it. Keep the same <CODE>...</CODE><EXPLANATION>...</EXPLANATION> format."
            )
            retry_text = model.generate_content(retry_prompt).text.strip()
            generated_code, explanation = parse_combined_response(retry_text)
            result, columns_used, exec_error = safe_execute(generated_code)
        except Exception:
            pass

    if exec_error or result is None:
        return {"success": False,
                "error": f"Could not execute query. {exec_error}",
                "query_type": query_type,
                "generated_code": generated_code}

    # If Gemini somehow skipped the explanation, build a fallback
    if not explanation:
        explanation = f"Query executed successfully. {serialize_result(result)[:300]}"

    payload = {
        "success":        True,
        "question":       question,
        "query_type":     query_type,
        "explanation":    explanation,
        "chart":          build_chart_data(result, query_type),
        "table":          result_to_table(result),
        "source":         get_source_for_columns(columns_used),
        "generated_code": generated_code,
        "cached":         False,
    }

    _CACHE[key] = payload
    return payload