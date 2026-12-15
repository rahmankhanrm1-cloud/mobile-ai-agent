import csv
import hashlib
import io
import json
import os
import re
from datetime import datetime, timezone
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

import requests
import streamlit as st
from bs4 import BeautifulSoup
from ddgs import DDGS
from docx import Document
from groq import Groq
from openpyxl import load_workbook
from pypdf import PdfReader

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
      .hero { padding: 0.3rem 0 0.55rem; }
      .hero h1 { font-size: 1.7rem; margin: 0; letter-spacing: -0.04em; }
      .hero p { color: #697386; margin: 0.25rem 0 0; font-size: 0.95rem; }
      [data-testid="stChatMessage"] { padding: 0.65rem 0.75rem; border-radius: 16px; }
      [data-testid="stChatInput"] { padding-bottom: 0.4rem; }
      .tool-caption { color: #697386; font-size: 0.82rem; margin: 0.2rem 0 0.35rem; }
    </style>
    <div class="hero">
      <h1>✦ Mobile AI Agent</h1>
      <p>Ask, search, read files, and automate from your phone.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

MAX_CONTEXT_CHARS = 20000
URL_PATTERN = re.compile(r"https?://[^\s<>()\[\]{}\"']+")


def get_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default) or default)
    except Exception:
        return os.getenv(name, default)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def build_system_prompt() -> str:
    return (
        "You are a concise, helpful personal assistant for a phone browser. "
        f"The current UTC date and time is {utc_now()}. "
        "Use web_search for current facts, news, references, or links. "
        "Use trigger_automation only when the user explicitly asks to automate an action "
        "and a webhook is configured. Cite useful URLs when web search or page reading is used. "
        "When attached file or web page context is provided, answer from that context and say "
        "when the context does not contain enough information."
    )


def get_groq_client():
    api_key = get_secret("GROQ_API_KEY")
    return Groq(api_key=api_key) if api_key else None


def get_available_models(client):
    excluded_terms = ("whisper", "guard", "tts", "vision")
    response = client.models.list()
    model_ids = []
    for model in response.data:
        model_id = str(getattr(model, "id", "")).strip()
        if not model_id or not getattr(model, "active", True):
            continue
        if any(term in model_id.lower() for term in excluded_terms):
            continue
        model_ids.append(model_id)

    preferred_models = ("openai/gpt-oss-120b", "llama-3.3-70b-versatile")
    return sorted(
        set(model_ids),
        key=lambda model_id: (
            preferred_models.index(model_id) if model_id in preferred_models else len(preferred_models),
            model_id.lower(),
        ),
    )


def web_search(query: str, max_results: int = 5) -> str:
    query = str(query).strip()[:300]
    if not query:
        return "Please provide a search query."
    try:
        results = list(DDGS().text(query, max_results=max(1, min(int(max_results), 8))))
        if not results:
            return f"No web results found for: {query}"
        lines = [f"Web results for '{query}':"]
        for index, result in enumerate(results, 1):
            title = result.get("title", "Untitled")
            url = result.get("href") or result.get("url", "")
            snippet = result.get("body") or result.get("snippet", "")
            lines.append(f"{index}. {title}\nURL: {url}\nSnippet: {snippet}")
        return "\n\n".join(lines)
    except Exception as exc:
        return f"Web search temporarily failed: {str(exc)}"


def clean_page_text(html_text: str) -> str:
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def read_web_page(url: str) -> str:
    url = url.strip().rstrip(".,;:!?)]}")
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MobileAIAgent/1.0)"}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        text = clean_page_text(response.text)
        if len(text) >= 200:
            return f"Readable page content from {url}:\n{text[:MAX_CONTEXT_CHARS]}"
    except Exception:
        pass

    try:
        fallback_url = "https://r.jina.ai/http://" + url.split("://", 1)[1]
        response = requests.get(fallback_url, headers=headers, timeout=20)
        response.raise_for_status()
        text = re.sub(r"\s+", " ", response.text).strip()
        return f"Readable page content from {url}:\n{text[:MAX_CONTEXT_CHARS]}"
    except Exception as exc:
        return f"Could not read {url}: {str(exc)}"


def extract_file_text(uploaded_file) -> str:
    data = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()
    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        parts = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(parts)
    if filename.endswith(".docx"):
        document = Document(io.BytesIO(data))
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            parts.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        return "\n".join(parts)
    if filename.endswith(".xlsx"):
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        parts = []
        for sheet in workbook.worksheets:
            parts.append(f"[Sheet: {sheet.title}]")
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(values):
                    parts.append(" | ".join(values))
        return "\n".join(parts)
    if filename.endswith(".csv"):
        text = data.decode("utf-8-sig", errors="replace")
        return "\n".join(" | ".join(row) for row in csv.reader(io.StringIO(text)))
    return data.decode("utf-8-sig", errors="replace")


def add_file_context(uploaded_file) -> str:
    signature = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("attached_file_signature") == signature:
        return ""
    try:
        content = extract_file_text(uploaded_file)
        content = content[:MAX_CONTEXT_CHARS]
        st.session_state.attached_file_signature = signature
        if not content.strip():
            return "The attached file did not contain readable text or table data."
        return (
            f"Attached file context ({uploaded_file.name}):\n{content}\n\n"
            "Use this file context when answering the user's next questions."
        )
    except Exception as exc:
        st.session_state.attached_file_signature = signature
        return f"Could not read attached file {uploaded_file.name}: {str(exc)}"


def trigger_automation(action: str, payload: dict, webhook_url: str) -> str:
    if not webhook_url:
        return "Automation was not sent because no webhook URL is configured."
    body = {
        "action": str(action),
        "payload": payload if isinstance(payload, dict) else {"value": payload},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        response = requests.post(webhook_url, json=body, timeout=20)
        response.raise_for_status()
        return f"Automation triggered successfully (HTTP {response.status_code})."
    except Exception as exc:
        return f"Automation failed: {str(exc)}"


def build_tools(webhook_url: str):
    tools = [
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
    if webhook_url:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "trigger_automation",
                    "description": "Trigger the configured Make.com, n8n, or Zapier webhook for an explicit automation request.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "description": "Action such as send_email, update_google_sheet, save_note, or custom_task.",
                            },
                            "payload": {
                                "type": "object",
                                "description": "JSON object with relevant details such as recipient, subject, body, row_data, or summary.",
                                "additionalProperties": True,
                            },
                        },
                        "required": ["action", "payload"],
                    },
                },
            }
        )
    return tools


def is_tool_request_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "tool_use_failed" in message or exc.__class__.__name__ == "BadRequestError"


def create_completion(client, model, messages, tools):
    request = {
        "model": model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 1400,
    }
    if tools:
        request["tools"] = tools
        request["tool_choice"] = "auto"
    try:
        return client.chat.completions.create(**request)
    except Exception as exc:
        if not tools or not is_tool_request_error(exc):
            raise
        fallback_request = {key: value for key, value in request.items() if key not in ("tools", "tool_choice")}
        return client.chat.completions.create(**fallback_request)


def run_agent(messages, model, client, webhook_url):
    tools = build_tools(webhook_url)
    response = create_completion(client, model, list(messages), tools)
    assistant_message = response.choices[0].message
    if not assistant_message.tool_calls:
        return assistant_message.content or "I couldn't generate a response."

    tool_messages = list(messages)
    assistant_dict = assistant_message.model_dump() if hasattr(assistant_message, "model_dump") else assistant_message
    tool_messages.append(assistant_dict)
    for tool_call in assistant_message.tool_calls:
        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {}
        if tool_call.function.name == "web_search":
            output = web_search(arguments.get("query", ""))
        elif tool_call.function.name == "trigger_automation":
            output = trigger_automation(
                arguments.get("action", "custom_task"),
                arguments.get("payload", {}),
                webhook_url,
            )
        else:
            output = "Unknown tool requested."
        tool_messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": output})

    final_response = create_completion(client, model, tool_messages, [])
    return final_response.choices[0].message.content or "I couldn't generate a response."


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
        help="Models are fetched live from the Groq API.",
    )
else:
    selected_model = None
    st.sidebar.warning("No active text chat models are available.")

webhook_url = st.sidebar.text_input(
    "Automation webhook URL",
    value=get_secret("WEBHOOK_URL"),
    type="password",
    placeholder="https://hook...",
    help="Paste a Make.com, n8n, or Zapier webhook URL. It is used only for explicit automation requests.",
)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": build_system_prompt()}]
else:
    st.session_state.messages[0]["content"] = build_system_prompt()

with st.popover("+ Attach File"):
    uploaded_file = st.file_uploader(
        "PDF, DOCX, XLSX, CSV, or TXT",
        type=["pdf", "docx", "xlsx", "csv", "txt"],
        label_visibility="collapsed",
    )
    if uploaded_file:
        file_context = add_file_context(uploaded_file)
        if file_context:
            st.session_state.messages.append({"role": "system", "content": file_context})
            st.success(f"Attached {uploaded_file.name}")

for message in st.session_state.messages:
    if message["role"] in ("user", "assistant"):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

st.markdown('<div class="tool-caption">Voice input</div>', unsafe_allow_html=True)
voice_input = st.audio_input("Record a voice message", label_visibility="collapsed")
prompt = st.chat_input("Message your assistant…")

voice_prompt = None
if voice_input and client:
    audio_bytes = voice_input.getvalue()
    audio_signature = hashlib.sha256(audio_bytes).hexdigest()
    if st.session_state.get("last_audio_signature") != audio_signature:
        try:
            transcription = client.audio.transcriptions.create(
                file=("voice.wav", audio_bytes),
                model="whisper-large-v3-turbo",
                response_format="text",
            )
            voice_prompt = getattr(transcription, "text", None) or str(transcription)
            st.session_state.last_audio_signature = audio_signature
        except Exception as exc:
            st.error(f"Voice transcription failed: {str(exc)}")
            st.session_state.last_audio_signature = audio_signature

incoming_prompt = prompt or voice_prompt
if incoming_prompt:
    urls = URL_PATTERN.findall(incoming_prompt)
    if urls:
        with st.spinner("Reading linked page…"):
            for url in urls[:2]:
                page_context = read_web_page(url)
                st.session_state.messages.append({"role": "system", "content": page_context})

    st.session_state.messages.append({"role": "user", "content": incoming_prompt})
    with st.chat_message("user"):
        st.markdown(incoming_prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                if not client or not selected_model:
                    raise RuntimeError("No Groq API client or active text chat model is available.")
                answer = run_agent(st.session_state.messages, selected_model, client, webhook_url)
            except Exception as exc:
                answer = f"I ran into an API error: `{str(exc)}`"
            st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
