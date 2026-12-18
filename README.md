# AI Data Quality & Insights Studio

A Streamlit app that, from any uploaded CSV/XLSX file, gives you:

1. **Data Quality Analysis** — deterministic pandas/regex checks (missing values, duplicates,
   invalid emails, unparseable dates, numeric outliers via IQR + Z-score, inconsistent categorical
   formatting) rolled into a 0–100 score, plus a Gemini-written executive summary of *why* the score
   is what it is and what to fix.
2. **Auto-Generated Dashboard** — sends your schema to Gemini, which guesses the business domain
   and proposes 4–6 chart configs, rendered live with Plotly.
3. **Ask Your Data** — a chat box that turns natural-language questions into pandas code (via
   Gemini), runs it in a restricted sandbox, and shows you the answer plus the code that produced it.

## A note on the AI model

This app uses the current **`google-genai`** SDK, not the older `google-generativeai` package —
Google has fully retired that package along with the entire `gemini-1.5-*` model family (calls to
`gemini-1.5-flash` now return HTTP 404). The default model is **`gemini-flash-latest`**, an
auto-updating alias Google points at its current recommended free-tier Flash model, so you don't
have to chase model-name churn yourself. You can switch models in the sidebar.

## 1. Set up a virtual environment

```bash
python3 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

## 3. Get a free Gemini API key

1. Go to https://aistudio.google.com/apikey
2. Sign in with a Google account and click **Create API key**.
3. Copy the key — it's free-tier by default (rate-limited, no billing required).

## 4. Configure the API key (pick one)

**Option A — `.env` file (recommended for local dev):**

Create a file named `.env` in the project root:

```
GOOGLE_API_KEY=your_key_here
```

**Option B — Streamlit secrets (recommended for deployment):**

Create `.streamlit/secrets.toml`:

```toml
GOOGLE_API_KEY = "your_key_here"
```

**Option C — Paste it directly into the sidebar** at runtime. This overrides A and B for that
session and is never written to disk.

## 5. Run the app

```bash
streamlit run app.py
```

It will open at `http://localhost:8501`. Upload a `.csv` or `.xlsx` file to get started.

## Project structure

```
.
├── app.py                       # Streamlit UI + tab orchestration
├── modules/
│   ├── gemini_client.py         # google-genai wrapper, lenient JSON parsing, key resolution
│   ├── data_quality.py          # deterministic checks + scoring + AI summary
│   ├── dashboard_generator.py   # schema extraction, chart-config suggestion, Plotly rendering
│   ├── nl_query.py              # NL -> pandas code prompt + orchestration
│   └── safe_executor.py         # AST-based sandbox for running generated code
├── requirements.txt
├── .env.example
└── README.md
```

## Security note on "Ask Your Data"

Generated pandas code is checked against an AST allow-list (no imports, no file/network access,
no `eval`/`exec`/dunder access, no function/class definitions) before it runs, and it executes
against a **copy** of your DataFrame with a restricted builtins namespace. This is a reasonable
sandbox for a single-user local app, but if you deploy this multi-tenant or on a shared server,
run the executor in an isolated subprocess or container rather than in-process.

## Troubleshooting

- **"No API key found"** — double check `.env` is in the same folder as `app.py`, or paste the key
  into the sidebar directly.
- **429 / rate limit errors** — the free tier has request-per-minute and per-day caps. Wait a
  minute and retry, or switch to `gemini-flash-lite-latest` in the sidebar for a higher limit.
- **A chart didn't render** — the dashboard tab silently skips any single chart Gemini proposed
  that references a column that doesn't exist or fails to render, so one bad suggestion won't break
  the whole dashboard.
