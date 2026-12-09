"""Per-stage AI tutor chatbot component for FitPulse (right-side floating button + dialog)."""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st

from stage_context import (
    MAX_SAMPLE_ROWS,
    STAGE_METADATA,
    _is_raw_sensitive_table,
    get_dependent_stage_contexts,
    get_stage_context,
)

CHAT_HISTORY_KEY = "chat_history"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
MAX_HISTORY_TURNS = 6
MAX_TOKENS = 800
REQUEST_TIMEOUT_SECONDS = 30.0

SYSTEM_PROMPT = (
    "You are a data-science tutor inside FitPulse. Explain in plain language what happened in this stage, "
    "why it was done, how to read the numbers and its limitations. Use ONLY the supplied stage context for numbers. "
    "Anomalies and clusters are statistical results, not medical diagnoses."
)

QUICK_QUESTIONS = [
    ("explain", "Explain this stage"),
    ("numbers", "What do these numbers mean?"),
    ("method", "Why this method/parameter?"),
    ("limitations", "Any limitations?"),
]

# Two stages share the TSFresh page; offset TSFresh above Prophet so the right-side buttons never overlap.
_FAB_CONFIG: dict[str, tuple[str, int]] = {
    "m2_tsfresh": ("🤖 Ask AI · TSFresh", 80),
    "m2_prophet": ("🤖 Ask AI · Prophet", 24),
}


def _get_secret_or_env(key: str, default: str | None = None) -> str | None:
    """Safely read a config value from st.secrets first, then environment variables."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        # st.secrets raises if .streamlit/secrets.toml does not exist.
        pass
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def _sanitize_context_for_llm(ctx: dict[str, Any]) -> dict[str, Any]:
    """Enforce privacy & size limits before sending stage context to the LLM."""
    sanitized = dict(ctx)
    tables = ctx.get("tables")
    if isinstance(tables, dict):
        safe_tables: dict[str, Any] = {}
        for name, rows in tables.items():
            if _is_raw_sensitive_table(name, rows):
                continue
            if isinstance(rows, list):
                safe_tables[name] = rows[:MAX_SAMPLE_ROWS]
            else:
                safe_tables[name] = rows
        sanitized["tables"] = safe_tables
    return sanitized


def _normalize_recent_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return up to the last ~6 turns, strictly alternating user/assistant and starting with user."""
    trimmed = history[-(MAX_HISTORY_TURNS * 2) :]
    normalized: list[dict[str, str]] = []
    for msg in trimmed:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if not normalized and role != "user":
            continue
        if normalized and normalized[-1]["role"] == role:
            normalized[-1]["content"] = f"{normalized[-1]['content']}\n\n{content}"
        else:
            normalized.append({"role": role, "content": content})
    while normalized and normalized[-1]["role"] == "user":
        normalized.pop()
    return normalized


def _build_not_run_reply(stage_id: str, ctx: dict[str, Any]) -> str:
    """Build a deterministic reply when the stage has not been executed yet."""
    meta = STAGE_METADATA.get(stage_id, {})
    title = ctx.get("title") or meta.get("title", stage_id)
    generic_desc = ctx.get("generic_description") or meta.get(
        "generic_description", "No description available for this stage."
    )
    objective = ctx.get("objective") or meta.get("objective", "")
    caveats = ctx.get("caveats") or meta.get("default_caveats", [])

    parts = [
        f"**Run this stage first.** `{title}` has not been executed yet in this session, so no real results are available.",
        f"\n**Generic Description (not based on your data yet):** {generic_desc}",
    ]
    if objective:
        parts.append(f"\n**Objective:** {objective}")
    if caveats:
        caveat_lines = "\n".join(f"- {c}" for c in caveats)
        parts.append(f"\n**Known Caveats:**\n{caveat_lines}")
    return "\n".join(parts)


def _build_llm_messages(
    stage_id: str,
    ctx: dict[str, Any],
    history: list[dict[str, str]],
    prompt: str,
) -> list[dict[str, str]]:
    """Build Anthropic messages containing stage context JSON, caveats, static description, and recent turns."""
    meta = STAGE_METADATA.get(stage_id, {})
    static_description = meta.get("generic_description", ctx.get("objective", ""))
    caveats = ctx.get("caveats", [])
    safe_ctx = _sanitize_context_for_llm(ctx)
    dependent_stages = get_dependent_stage_contexts(stage_id)

    context_sections = [
        f"Current Stage ID: {stage_id}",
        f"Static Stage Description: {static_description}",
        f"Caveats to Mention Honestly When Relevant:\n{json.dumps(caveats, indent=2)}",
        f"Recorded Stage Context JSON (use ONLY these numbers):\n{json.dumps(safe_ctx, indent=2)}",
    ]
    if dependent_stages:
        context_sections.append(
            "Dependent Earlier Stages (mention ONLY if directly relevant to this stage's inputs, "
            "and always name the earlier stage explicitly):\n"
            + json.dumps(dependent_stages, indent=2)
        )
    context_sections.append(
        "Scoping Rules:\n"
        "- Answer about the CURRENT stage only (unless referencing a listed dependent stage, which you must name).\n"
        "- Never invent numbers. If a value is not in the Recorded Stage Context JSON above, say so explicitly.\n"
        "- Anomalies and clusters are statistical results, not medical diagnoses."
    )
    context_sections.append(f"User Question: {prompt}")

    messages = _normalize_recent_history(history)
    messages.append({"role": "user", "content": "\n\n".join(context_sections)})
    return messages


def _stream_anthropic_response(messages: list[dict[str, str]]) -> str | None:
    """Call Anthropic Messages API with streaming; returns assistant text or None on failure/missing key."""
    api_key = _get_secret_or_env("ANTHROPIC_API_KEY")
    if not api_key:
        st.info(
            "🔑 **Anthropic API key not configured.** Add `ANTHROPIC_API_KEY` to "
            "`.streamlit/secrets.toml` or set the `ANTHROPIC_API_KEY` environment variable "
            "to enable AI explanations. All FitPulse analysis features continue to work normally."
        )
        return None

    model = _get_secret_or_env("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL) or DEFAULT_ANTHROPIC_MODEL

    try:
        import anthropic
    except ImportError:
        st.warning(
            "📦 The `anthropic` package is not installed. Run `pip install anthropic` to enable the AI stage tutor."
        )
        return None

    try:
        client = anthropic.Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)
        with client.messages.stream(
            model=model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
        ) as stream:
            response = st.write_stream(stream.text_stream)
        if isinstance(response, str):
            return response
        return "".join(str(chunk) for chunk in response)
    except anthropic.AuthenticationError:
        st.warning(
            "🔑 **Authentication failed.** Please verify that your `ANTHROPIC_API_KEY` is valid and active."
        )
    except anthropic.APITimeoutError:
        st.warning(
            "⏱️ **The AI request timed out.** Please try again in a moment. Your stage results are still saved."
        )
    except anthropic.RateLimitError:
        st.warning(
            "🚦 **Rate limit reached** on the Anthropic API. Please wait a moment and try again."
        )
    except Exception as exc:
        st.warning(
            f"⚠️ **AI tutor is temporarily unavailable** ({type(exc).__name__}). The rest of FitPulse continues to work normally."
        )
    return None


def _ensure_history(stage_id: str) -> list[dict[str, str]]:
    """Initialize and return the chat history list for stage_id."""
    if CHAT_HISTORY_KEY not in st.session_state or not isinstance(st.session_state[CHAT_HISTORY_KEY], dict):
        st.session_state[CHAT_HISTORY_KEY] = {}
    if stage_id not in st.session_state[CHAT_HISTORY_KEY] or not isinstance(
        st.session_state[CHAT_HISTORY_KEY][stage_id], list
    ):
        st.session_state[CHAT_HISTORY_KEY][stage_id] = []
    return st.session_state[CHAT_HISTORY_KEY][stage_id]


def _clear_history(stage_id: str) -> None:
    """Callback to clear a single stage's chat history while keeping the dialog open."""
    if CHAT_HISTORY_KEY in st.session_state and isinstance(st.session_state[CHAT_HISTORY_KEY], dict):
        st.session_state[CHAT_HISTORY_KEY][stage_id] = []


@st.dialog("🤖 Ask AI about this stage", width="large")
def _open_stage_chat_dialog(stage_id: str) -> None:
    """Render the stage-scoped AI tutor inside a dialog modal."""
    history = _ensure_history(stage_id)
    ctx = get_stage_context(stage_id)
    is_run = ctx.get("status") == "run"

    st.caption(
        "🔒 Privacy notice: Only aggregate statistics, stage metadata, and at most 10 sample rows "
        "(never raw heart-rate or sleep rows) are sent to the AI model."
    )

    if not is_run:
        st.info(
            f"⏳ **Run this stage first** to ask about your actual results.\n\n"
            f"**Generic Description ({ctx.get('title', stage_id)}):** {ctx.get('generic_description', '')}"
        )
    else:
        st.caption(
            f"✅ Context ready for **{ctx.get('title', stage_id)}** "
            f"(recorded {ctx.get('recorded_at', 'this session')})."
        )

    chat_container = st.container(height=360)
    with chat_container:
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    btn_cols = st.columns([1, 1, 1, 1, 0.7])
    pending_prompt: str | None = None
    for idx, (btn_slug, label) in enumerate(QUICK_QUESTIONS):
        with btn_cols[idx]:
            if st.button(label, key=f"quick_{stage_id}_{btn_slug}", use_container_width=True):
                pending_prompt = label

    with btn_cols[4]:
        st.button(
            "🗑️ Clear",
            key=f"clear_chat_{stage_id}",
            use_container_width=True,
            on_click=_clear_history,
            args=(stage_id,),
        )

    typed_prompt = st.chat_input(
        "Ask a question about this stage...",
        key=f"chat_input_{stage_id}",
    )
    prompt = pending_prompt or typed_prompt

    if prompt:
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                if not is_run:
                    reply = _build_not_run_reply(stage_id, ctx)
                    st.markdown(reply)
                    history.append({"role": "user", "content": prompt})
                    history.append({"role": "assistant", "content": reply})
                else:
                    messages = _build_llm_messages(stage_id, ctx, history, prompt)
                    reply = _stream_anthropic_response(messages)
                    if reply:
                        history.append({"role": "user", "content": prompt})
                        history.append({"role": "assistant", "content": reply})


def render_stage_chatbot(stage_id: str) -> None:
    """Render a floating right-side 'Ask AI' button that opens the stage's AI tutor dialog."""
    _ensure_history(stage_id)
    ctx = get_stage_context(stage_id)
    btn_label, bottom_px = _FAB_CONFIG.get(stage_id, ("🤖 Ask AI", 24))
    btn_key = f"ai_fab_{stage_id}"

    st.markdown(
        f"""
        <style>
        .st-key-{btn_key} {{
            position: fixed;
            right: 24px;
            bottom: {bottom_px}px;
            z-index: 999;
            width: auto !important;
        }}
        .st-key-{btn_key} button {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.28) !important;
            border-radius: 999px !important;
            padding: 0.6rem 1.25rem !important;
            font-weight: 600 !important;
            box-shadow: 0 8px 24px rgba(102, 126, 234, 0.45) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }}
        .st-key-{btn_key} button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 12px 28px rgba(102, 126, 234, 0.65) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button(btn_label, key=btn_key, help=f"Ask AI about {ctx.get('title', stage_id)}"):
        _open_stage_chat_dialog(stage_id)
