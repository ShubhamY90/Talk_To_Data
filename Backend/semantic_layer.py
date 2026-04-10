# semantic_layer.py
# The metric dictionary — the trust backbone of the entire system.
# Every Gemini prompt includes this so "profit" always means the same thing.

METRICS = {
    "sales": {
        "column": "Sales",
        "aggregation": "SUM",
        "description": "Gross revenue before any deductions (in USD)",
        "source_table": "superstore.csv",
        "source_column": "Sales"
    },
    "profit": {
        "column": "Profit",
        "aggregation": "SUM",
        "description": "Net profit after discounts and shipping costs (in USD)",
        "source_table": "superstore.csv",
        "source_column": "Profit"
    },
    "orders": {
        "column": "Order ID",
        "aggregation": "COUNT_DISTINCT",
        "description": "Number of unique orders placed",
        "source_table": "superstore.csv",
        "source_column": "Order ID"
    },
    "quantity": {
        "column": "Quantity",
        "aggregation": "SUM",
        "description": "Total units sold across all products",
        "source_table": "superstore.csv",
        "source_column": "Quantity"
    },
    "discount": {
        "column": "Discount",
        "aggregation": "AVG",
        "description": "Average discount rate applied (0.0 to 1.0 scale)",
        "source_table": "superstore.csv",
        "source_column": "Discount"
    },
    "profit_margin": {
        "column": "Profit",
        "aggregation": "SUM(Profit)/SUM(Sales)",
        "description": "Profit as a percentage of sales revenue",
        "source_table": "superstore.csv",
        "source_column": "Profit, Sales"
    },
    "customers": {
        "column": "Customer ID",
        "aggregation": "COUNT_DISTINCT",
        "description": "Number of unique customers who placed orders",
        "source_table": "superstore.csv",
        "source_column": "Customer ID"
    }
}

DIMENSIONS = {
    "Region":       "Geographic sales region (West, East, Central, South)",
    "Category":     "Product category (Furniture, Office Supplies, Technology)",
    "Sub-Category": "Product sub-category (Chairs, Binders, Phones, etc.)",
    "Segment":      "Customer segment (Consumer, Corporate, Home Office)",
    "State":        "US state where the order was shipped",
    "Ship Mode":    "Shipping method (First Class, Second Class, Standard Class, Same Day)",
    "City":         "City where the order was shipped"
}

TIME_COLUMN = "Order Date"
DATE_FORMAT  = "%Y-%m-%d"

QUERY_TYPES = {
    "change": [
        "drop", "increase", "decrease", "change", "why did", "what happened",
        "rose", "fell", "went up", "went down", "trend", "last year", "last month"
    ],
    "compare": [
        "vs", "versus", "compare", "compared", "difference between",
        "which is better", "between"
    ],
    "breakdown": [
        "breakdown", "makes up", "composed of", "what is", "show me",
        "decompose", "split", "distribution", "by region", "by category",
        "top", "bottom", "rank"
    ],
    "summarize": [
        "summary", "summarize", "overview", "weekly", "monthly", "daily",
        "report", "highlight", "key metrics", "give me"
    ]
}


def detect_query_type(question: str) -> str:
    """Detect which of the 4 use cases applies to the user's question."""
    question_lower = question.lower()
    scores = {qtype: 0 for qtype in QUERY_TYPES}
    for qtype, keywords in QUERY_TYPES.items():
        for kw in keywords:
            if kw in question_lower:
                scores[qtype] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "breakdown"


def get_metric_context() -> str:
    """Format metric definitions for injection into Gemini prompts."""
    lines = ["METRIC DEFINITIONS (always use these exact column names and aggregations):"]
    for name, meta in METRICS.items():
        lines.append(
            f"  - {name}: {meta['description']} "
            f"| column='{meta['column']}' | agg={meta['aggregation']}"
        )
    lines.append("\nDIMENSION COLUMNS (use for groupby operations):")
    for col, desc in DIMENSIONS.items():
        lines.append(f"  - {col}: {desc}")
    lines.append(f"\nTIME COLUMN: '{TIME_COLUMN}' (already parsed as datetime — do NOT call pd.to_datetime on it)")
    return "\n".join(lines)


def get_source_for_columns(columns_used: list) -> dict:
    """Build the source citation object for a given list of columns."""
    return {
        "table":   "superstore.csv",
        "columns": columns_used,
        "metric_definitions": {
            name: meta["description"]
            for name, meta in METRICS.items()
            if meta["column"] in columns_used
        }
    }
    
# Add this at the bottom of semantic_layer.py (keep everything else identical)

def get_metric_context() -> str:
    """Kept for backward-compat. Full context now only built on-demand in query_engine."""
    return ""   # query_engine uses get_relevant_metrics() instead