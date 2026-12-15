import html
import os
import re
from html.parser import HTMLParser
from urllib.parse import quote_plus, urljoin
from urllib.request import Request, urlopen

import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="Mobile AI Agent",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      #MainMenu, footer, header { visibility: hidden; }
      .block-container { max-width: 760px; padding: 1rem 0.85rem 5.5rem; }
      .hero { padding: 0.3rem 0 0.7rem; }
      .hero h1 { font-size: 1.7rem; margin: 0; letter-spacing: -0.04em; }
      .hero p { color: #697386; margin: 0.25rem 0 0; font-size: 0.95rem; }
      [data-testid="stChatMessage"] { padding: 0.65rem 0.75rem; border-radius: 16px; }
      [data-testid="stChatInput"] { padding-bottom: 0.5rem; }
      .result { border-left: 3px solid #6d5dfc; padding: 0.25rem 0.75rem; margin: 0.4rem 0; }
      .result a { text-decoration: none; font-weight: 600; }
      .result small { color: #697386; }
    </style>
    <div class="hero">
      <h1>✦ Mobile AI Agent</h1>
      <p>A fast personal assistant with optional web search.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


class SearchParser(HTMLParser):
    """Extract result titles, URLs, and snippets from DuckDuckGo HTML results."""

    def __init__(self):
        super().__init__()
        self.results = []
        self._current = None
        self._capture_title = False
        self._capture_snippet = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "")
        if tag == "a" and "result__a" in classes:
            self._current = {"title": "", "url": attrs.get("href", "")}
            self._capture_title = True
        elif self._current and tag == "a" and "result__snippet" in classes:
            self._capture_snippet = True
        elif self._current and tag == "a" and "result__url" in classes:
            self._capture_snippet = True

    def handle_data(self, data):
        if self._current and self._capture_title:
            self._current["title"] += data
        elif self._current and self._capture_snippet:
            self._current["snippet"] = self._current.get("snippet", "") + data

    def handle_endtag(self, tag):
        if tag == "a" and self._capture_title and self._current:
            self._capture_title = False
        elif tag == "a" and self._capture_snippet:
            self._capture_snippet = False
            if self._current.get("title"):
                self.results.append(self._current)
                self._current = None


def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web without requiring a second API key."""
    query = str(query).strip()[:300]
    if not query:
        return "Please provide a search query."
    request = Request(
        "https://html.duckduckgo.com/html/?q=" + quote_plus(query),
        headers={"User-Agent": "Mozilla/5.0 (compatible; MobileAIAgent/1.0)"},
    )
    try:
        with urlopen(request, timeout=10) as response:
            page = response.read().decode("utf-8", errors="ignore")
        parser = SearchParser()
        parser.feed(page)
        results = parser.results[:max(1, min(int(max_results), 8))]
        if not results:
            return f"No web results found for: {query}"
        lines = [f"Web results for '{query}':"]
        for index, result in enumerate(results, 1):
            title = re.sub(r"\s+", " ", html.unescape(result.get("title", ""))).strip()
            url = result.get("url", "")
            snippet = re.sub(r"\s+", " ", html.unescape(result.get("snippet", ""))).strip()
            lines.append(f"{index}. {title}\nURL: {url}\nSnippet: {snippet}")
        return "\n\n".join(lines)
    except Exception as exc:
        return f"Web search temporarily failed: {type(exc).__name__}. Answer without search if possible."


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the public web for current facts, news, references, or links.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "A concise web search query."}},
                "required": ["query"],
            },
        },
    }
]


def get_secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, default)
    except Exception:
        return os.getenv(name, default)


def get_groq_client():
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def get_available_models(client):
    excluded_terms = ("whisper", "guard", "tts")
    response = client.models.list()
    model_ids = []
    for model in response.data:
        model_id = str(getattr(model, "id", "")).strip()
        if not model_id or not getattr(model, "active", True):
            continue
        if any(term in model_id.lower() for term in excluded_terms):
            continue
        model_ids.append(model_id)

    preferred_model = "openai/gpt-oss-120b"
    return sorted(model_ids, key=lambda model_id: (model_id != preferred_model, model_id.lower()))


def run_agent(messages, model, client):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.3,
        max_tokens=1200,
    )
    message = response.choices[0].message
    if not message.tool_calls:
        return message.content or "I couldn't generate a response."
    messages.append(message)
    for tool_call in message.tool_calls:
        if tool_call.function.name == "web_search":
            import json
            arguments = json.loads(tool_call.function.arguments or "{}")
            output = web_search(arguments.get("query", ""))
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": output})
    final = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,
        max_tokens=1400,
    )
    return final.choices[0].message.content or "I couldn't generate a response."


client = get_groq_client()
available_models = []
if client:
    try:
        available_models = get_available_models(client)
    except Exception as exc:
        st.sidebar.error(f"Could not fetch Groq models: {str(exc)}")
else:
    st.sidebar.info("Add GROQ_API_KEY to Streamlit secrets to load Groq models.")

if available_models:
    selected_model = st.sidebar.selectbox(
        "Groq model",
        available_models,
        index=0,
        help="Models are fetched live from the Groq API."
    )
else:
    selected_model = None
    st.sidebar.warning("No active text chat models are available.")


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are a concise, helpful personal assistant for a phone browser. "
                "Use the web_search tool when the user asks for current information or links. "
                "When using search, cite the most relevant URLs in your answer."
            ),
        }
    ]

for message in st.session_state.messages:
    if message["role"] in ("user", "assistant"):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

prompt = st.chat_input("Message your assistant…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                if not client or not selected_model:
                    raise RuntimeError("No Groq API client or active text chat model is available.")
                answer = run_agent(st.session_state.messages, selected_model, client)
            except Exception as exc:
                answer = f"I ran into an API error: `{str(exc)}`"
            st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
