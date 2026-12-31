"""
dashboard_generator.py
-----------------------
Sends a compact schema summary (columns, dtypes, sample rows) to Gemini and
asks it to (a) guess the business domain and (b) propose 4-6 chart configs.
Charts are then rendered with Plotly Express. If the LLM output is malformed
or a proposed chart references columns that don't exist, we skip that chart
rather than crashing the whole dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .gemini_client import GeminiClient, GeminiError

VALID_CHART_TYPES = {"bar", "line", "pie", "scatter", "histogram"}
VALID_AGGS = {"sum", "avg", "mean", "count", "none"}


@dataclass
class ChartConfig:
    chart_type: str
    x: Optional[str]
    y: Optional[str]
    agg: str
    title: str


def get_schema_summary(df: pd.DataFrame, sample_rows: int = 5) -> Dict[str, Any]:
    columns = []
    for col in df.columns:
        columns.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "n_unique": int(df[col].nunique(dropna=True)),
                "sample_values": df[col].dropna().astype(str).head(3).tolist(),
            }
        )
    return {
        "n_rows": len(df),
        "columns": columns,
        "sample_rows": df.head(sample_rows).astype(str).to_dict(orient="records"),
    }


def suggest_charts(client: GeminiClient, schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns {"domain": str, "charts": [ChartConfig, ...]}.
    Falls back to a small set of generic charts if the API/JSON parse fails.
    """
    prompt = f"""You are a data visualization expert. Given this dataset schema (column names,
types, cardinality, and a few sample rows), do two things:

1. Guess the business domain/context in 2-4 words (e.g. "Retail Sales", "Healthcare Patient Records",
   "Logistics / Shipping", "HR Workforce Data", "Satellite Telemetry").
2. Propose 4 to 6 chart configurations that would make an insightful auto-generated dashboard for
   this data. Prefer a mix of chart types. Only reference column names that actually exist below.

SCHEMA:
{schema}

Respond as JSON with exactly this shape:
{{
  "domain": "string",
  "charts": [
    {{
      "chart_type": "bar" | "line" | "pie" | "scatter" | "histogram",
      "x": "column_name or null",
      "y": "column_name or null (null for histogram/pie value counts)",
      "agg": "sum" | "avg" | "count" | "none",
      "title": "Human readable chart title"
    }}
  ]
}}
"""
    try:
        raw = client.generate_json(prompt, temperature=0.3, max_output_tokens=1200)
        domain = str(raw.get("domain", "General")).strip()
        charts_raw = raw.get("charts", [])
        columns = {c["name"] for c in schema["columns"]}
        charts: List[ChartConfig] = []
        for c in charts_raw:
            chart_type = str(c.get("chart_type", "")).lower().strip()
            agg = str(c.get("agg", "none")).lower().strip()
            x, y = c.get("x"), c.get("y")
            if chart_type not in VALID_CHART_TYPES:
                continue
            if x is not None and x not in columns:
                continue
            if y is not None and y not in columns:
                continue
            if agg not in VALID_AGGS:
                agg = "none"
            charts.append(
                ChartConfig(
                    chart_type=chart_type,
                    x=x,
                    y=y,
                    agg=agg,
                    title=str(c.get("title", f"{chart_type.title()} chart")),
                )
            )
        if not charts:
            raise GeminiError("No valid charts returned by model.")
        return {"domain": domain, "charts": charts, "ai_generated": True}
    except GeminiError:
        return {"domain": "General", "charts": _fallback_charts(schema), "ai_generated": False}


def _fallback_charts(schema: Dict[str, Any]) -> List[ChartConfig]:
    """Simple heuristic charts used only if the Gemini call/parse fails."""
    columns = schema["columns"]
    numeric_cols = [c["name"] for c in columns if "int" in c["dtype"] or "float" in c["dtype"]]
    # pandas 3.x reports plain text columns as dtype "str" (not "object" as in older pandas),
    # so match both to keep this fallback working across pandas versions.
    text_dtypes = {"object", "str", "string"}
    categorical_cols = [c["name"] for c in columns if c["dtype"] in text_dtypes and c["n_unique"] <= 30]

    charts: List[ChartConfig] = []
    if categorical_cols and numeric_cols:
        charts.append(ChartConfig("bar", categorical_cols[0], numeric_cols[0], "sum",
                                   f"Total {numeric_cols[0]} by {categorical_cols[0]}"))
    if numeric_cols:
        charts.append(ChartConfig("histogram", numeric_cols[0], None, "none",
                                   f"Distribution of {numeric_cols[0]}"))
    if categorical_cols:
        charts.append(ChartConfig("pie", categorical_cols[0], None, "count",
                                   f"Share by {categorical_cols[0]}"))
    if len(numeric_cols) >= 2:
        charts.append(ChartConfig("scatter", numeric_cols[0], numeric_cols[1], "none",
                                   f"{numeric_cols[1]} vs {numeric_cols[0]}"))
    return charts


def render_chart(df: pd.DataFrame, config: ChartConfig) -> Optional[go.Figure]:
    try:
        agg_map = {"sum": "sum", "avg": "mean", "mean": "mean", "count": "count"}

        if config.chart_type == "histogram":
            return px.histogram(df, x=config.x, title=config.title)

        if config.chart_type == "pie":
            if config.agg == "count" or config.y is None:
                counts = df[config.x].value_counts().reset_index()
                counts.columns = [config.x, "count"]
                return px.pie(counts, names=config.x, values="count", title=config.title)
            grouped = df.groupby(config.x, dropna=True)[config.y].agg(agg_map.get(config.agg, "sum")).reset_index()
            return px.pie(grouped, names=config.x, values=config.y, title=config.title)

        if config.chart_type in ("bar", "line"):
            if config.y is None:
                counts = df[config.x].value_counts().reset_index()
                counts.columns = [config.x, "count"]
                plot_df, y_col = counts, "count"
            elif config.agg in ("none",):
                plot_df, y_col = df, config.y
            else:
                plot_df = df.groupby(config.x, dropna=True)[config.y].agg(agg_map.get(config.agg, "sum")).reset_index()
                y_col = config.y
            fn = px.bar if config.chart_type == "bar" else px.line
            return fn(plot_df, x=config.x, y=y_col, title=config.title)

        if config.chart_type == "scatter":
            return px.scatter(df, x=config.x, y=config.y, title=config.title)

    except Exception:
        return None
    return None
