"""
data_quality.py
----------------
All deterministic (non-LLM) data quality checks live here, plus a scoring
function. The LLM is only ever used to *narrate* these already-computed,
reproducible numbers - it never decides the score itself, so the score is
stable and auditable regardless of model variance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from .gemini_client import GeminiClient, GeminiError

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def _is_textual(series: pd.Series) -> bool:
    """True for legacy `object` string columns AND pandas >=2.x/3.x dedicated
    string dtypes (pandas 3.0 made `str` the default inferred dtype for text
    columns instead of `object`, so checking `dtype == object` alone misses them)."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


@dataclass
class DataQualityReport:
    n_rows: int
    n_cols: int
    missing_pct_overall: float
    missing_by_column: Dict[str, float]
    duplicate_rows: int
    duplicate_pct: float
    invalid_emails: Dict[str, int]
    invalid_dates: Dict[str, int]
    outliers: Dict[str, int]
    outliers_total: int
    inconsistent_categoricals: Dict[str, List[str]]
    score: int = 0
    score_breakdown: Dict[str, float] = field(default_factory=dict)


def _looks_like_email_column(col_name: str, series: pd.Series) -> bool:
    if "email" in col_name.lower():
        return True
    sample = series.dropna().astype(str).head(20)
    if len(sample) == 0:
        return False
    hits = sample.str.contains("@", regex=False).sum()
    return hits / len(sample) > 0.5


def _looks_like_date_column(col_name: str, series: pd.Series) -> bool:
    name_hit = bool(re.search(r"date|time|_dt$|_at$", col_name.lower()))
    if pd.api.types.is_datetime64_any_dtype(series):
        return False  # already proper datetime, nothing to validate
    return name_hit


def _detect_outliers(series: pd.Series, z_threshold: float = 3.0) -> int:
    """
    Flags a value as an outlier if EITHER the IQR method (robust, good for
    skewed data) OR the Z-score method (scipy.stats.zscore, good for
    roughly-normal data) flags it. Using the union catches more genuine
    outliers than either method alone while each method's false positives
    are cross-checked by requiring at least one method to trigger.
    """
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return 0

    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    iqr_flags = pd.Series(False, index=numeric.index)
    if iqr > 0:
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_flags = (numeric < lower) | (numeric > upper)

    z_flags = pd.Series(False, index=numeric.index)
    if numeric.std(ddof=0) > 0:
        z_scores = np.abs(stats.zscore(numeric.to_numpy()))
        z_flags = pd.Series(z_scores > z_threshold, index=numeric.index)

    return int((iqr_flags | z_flags).sum())


def _normalize_category_value(value: str) -> str:
    """Collapse case, punctuation, and whitespace to spot likely duplicates like
    'NY' / 'N.Y.' / 'new york'."""
    cleaned = re.sub(r"[.\-_]", "", value.strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _detect_inconsistent_categories(series: pd.Series, max_unique: int = 50) -> List[str]:
    values = series.dropna().astype(str)
    unique_vals = values.unique()
    if len(unique_vals) == 0 or len(unique_vals) > max_unique:
        return []  # skip free-text / high-cardinality columns - not categorical
    groups: Dict[str, List[str]] = {}
    for val in unique_vals:
        key = _normalize_category_value(val)
        groups.setdefault(key, []).append(val)
    inconsistent = [variants for variants in groups.values() if len(variants) > 1]
    return [v for group in inconsistent for v in group]


def compute_metrics(df: pd.DataFrame) -> DataQualityReport:
    n_rows, n_cols = df.shape

    missing_by_column = (df.isna().mean() * 100).round(2).to_dict()
    missing_pct_overall = round(float(df.isna().values.mean() * 100), 2) if n_rows and n_cols else 0.0

    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = round((duplicate_rows / n_rows) * 100, 2) if n_rows else 0.0

    invalid_emails: Dict[str, int] = {}
    invalid_dates: Dict[str, int] = {}
    outliers: Dict[str, int] = {}
    inconsistent_categoricals: Dict[str, List[str]] = {}

    for col in df.columns:
        series = df[col]

        if _is_textual(series) and _looks_like_email_column(col, series):
            non_null = series.dropna().astype(str)
            bad = non_null[~non_null.str.match(EMAIL_REGEX)]
            if len(bad) > 0:
                invalid_emails[col] = int(len(bad))

        if _is_textual(series) and _looks_like_date_column(col, series):
            non_null = series.dropna().astype(str)
            if len(non_null) > 0:
                parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
                bad_count = int(parsed.isna().sum())
                if bad_count > 0:
                    invalid_dates[col] = bad_count

        if pd.api.types.is_numeric_dtype(series):
            count = _detect_outliers(series)
            if count > 0:
                outliers[col] = count

        if _is_textual(series):
            variants = _detect_inconsistent_categories(series)
            if variants:
                inconsistent_categoricals[col] = sorted(set(variants))

    outliers_total = sum(outliers.values())

    report = DataQualityReport(
        n_rows=n_rows,
        n_cols=n_cols,
        missing_pct_overall=missing_pct_overall,
        missing_by_column=missing_by_column,
        duplicate_rows=duplicate_rows,
        duplicate_pct=duplicate_pct,
        invalid_emails=invalid_emails,
        invalid_dates=invalid_dates,
        outliers=outliers,
        outliers_total=outliers_total,
        inconsistent_categoricals=inconsistent_categoricals,
    )
    _apply_score(report)
    return report


def _apply_score(report: DataQualityReport) -> None:
    """
    Deterministic 0-100 quality score. Every deduction is capped so a single
    bad metric can't tank the whole score unfairly, and the breakdown is kept
    so the UI (and the LLM summary) can explain exactly where points were lost.
    """
    n_rows = max(report.n_rows, 1)
    total_cells = max(report.n_rows * report.n_cols, 1)

    missing_penalty = min(report.missing_pct_overall * 0.6, 30)
    duplicate_penalty = min(report.duplicate_pct * 0.8, 20)

    bad_email_count = sum(report.invalid_emails.values())
    email_penalty = min((bad_email_count / n_rows) * 100 * 0.5, 15) if bad_email_count else 0.0

    bad_date_count = sum(report.invalid_dates.values())
    date_penalty = min((bad_date_count / n_rows) * 100 * 0.5, 15) if bad_date_count else 0.0

    outlier_penalty = min((report.outliers_total / total_cells) * 100 * 1.5, 10)

    inconsistent_penalty = min(len(report.inconsistent_categoricals) * 2.5, 10)

    breakdown = {
        "missing_values": round(missing_penalty, 2),
        "duplicate_rows": round(duplicate_penalty, 2),
        "invalid_emails": round(email_penalty, 2),
        "invalid_dates": round(date_penalty, 2),
        "outliers": round(outlier_penalty, 2),
        "inconsistent_categories": round(inconsistent_penalty, 2),
    }
    total_penalty = sum(breakdown.values())
    report.score = int(round(max(0, min(100, 100 - total_penalty))))
    report.score_breakdown = breakdown


def get_ai_summary(client: GeminiClient, report: DataQualityReport) -> str:
    """Ask Gemini to explain the (already-computed) score and suggest cleanup actions."""
    top_missing = sorted(report.missing_by_column.items(), key=lambda kv: kv[1], reverse=True)[:5]

    prompt = f"""You are a senior data quality analyst. Below is a deterministic data quality
report computed programmatically for a dataset. Write a concise executive summary (150-220 words)
in plain business English explaining WHY the score is what it is, and then give 3-5 specific,
actionable cleanup recommendations as a bullet list. Do not invent numbers that aren't given below.

DATA QUALITY SCORE: {report.score}/100
Score breakdown (points deducted): {report.score_breakdown}

Rows: {report.n_rows}, Columns: {report.n_cols}
Overall missing values: {report.missing_pct_overall}%
Top columns by missing %: {top_missing}
Duplicate rows: {report.duplicate_rows} ({report.duplicate_pct}%)
Invalid emails by column: {report.invalid_emails}
Invalid/unparseable dates by column: {report.invalid_dates}
Numeric outliers by column (IQR + Z-score methods): {report.outliers}
Columns with inconsistent categorical formatting (e.g. "NY" vs "N.Y." vs "New York"): {list(report.inconsistent_categoricals.keys())}

Format your response as:
**Executive Summary**
<paragraph>

**Recommended Actions**
- <action 1>
- <action 2>
...
"""
    try:
        return client.generate_text(prompt, temperature=0.4, max_output_tokens=700)
    except GeminiError as exc:
        return f"_AI summary unavailable: {exc}_"
