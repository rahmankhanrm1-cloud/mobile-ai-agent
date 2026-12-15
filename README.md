# Mobile AI Agent

A minimal, mobile-responsive Streamlit personal assistant powered by Groq. It can optionally search the public web through a built-in DuckDuckGo HTML search tool when the model decides current information is needed.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Add your key to `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your-groq-api-key"
# Optional:
# GROQ_MODEL = "llama-3.3-70b-versatile"
```

For Streamlit Community Cloud, add `GROQ_API_KEY` under **Settings → Secrets**.
