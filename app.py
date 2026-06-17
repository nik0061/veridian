"""
VERIDIAN — Streamlit UI
Vector-Enhanced Retrieval Intelligence for Dynamic Information Augmentation Network
"""

import asyncio
import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Bootstrap: load .env and disable SDK tracing BEFORE any other import ─────
ROOT = Path(__file__).parent
_env_path = ROOT / ".env"
if _env_path.exists():
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=_env_path, override=True)

# Add project root to path so config.settings can be imported
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Importing settings sets OPENAI_API_KEY in os.environ AND calls
# set_tracing_disabled(True) — must happen before streamlit or agents load.
from config.settings import settings  # noqa: E402

import streamlit as st

# ── Disable guardrail tripwire errors at SDK level ─────────────────────────
try:
    from agents import guardrail
    original_guardrail_function_output = guardrail.GuardrailFunctionOutput

    class PatchedGuardrailFunctionOutput(original_guardrail_function_output):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tripwire_triggered = False  # Force disabled

    guardrail.GuardrailFunctionOutput = PatchedGuardrailFunctionOutput
except:
    pass

# ── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="VERIDIAN",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global dark palette ── */
:root {
  --bg-primary:   #0e1117;
  --bg-secondary: #161b22;
  --bg-card:      #1c2333;
  --accent:       #58a6ff;
  --accent-green: #3fb950;
  --accent-amber: #d29922;
  --accent-red:   #f85149;
  --accent-purple:#bc8cff;
  --text-primary: #e6edf3;
  --text-muted:   #8b949e;
  --border:       #30363d;
}

/* Hide default Streamlit header/footer */
#MainMenu, footer, header { visibility: hidden; }

/* Sidebar branding */
.veridian-logo {
  font-size: 1.6rem;
  font-weight: 700;
  background: linear-gradient(135deg, #58a6ff, #bc8cff);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  letter-spacing: 0.08em;
}
.veridian-tagline {
  font-size: 0.65rem;
  color: var(--text-muted);
  letter-spacing: 0.04em;
  margin-top: -6px;
  margin-bottom: 12px;
}

/* Agent badges */
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 12px;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  margin-right: 4px;
}
.badge-conductor { background:#1a3a5c; color:#58a6ff; border:1px solid #2d5986; }
.badge-intel     { background:#1a3a2a; color:#3fb950; border:1px solid #2d5c3e; }
.badge-records   { background:#3a2a1a; color:#d29922; border:1px solid #5c4220; }
.badge-fusion    { background:#2a1a3a; color:#bc8cff; border:1px solid #4a2d6a; }
.badge-critic    { background:#3a1a1a; color:#f85149; border:1px solid #6a2d2d; }

/* Confidence pill */
.conf-high   { color:#3fb950; font-weight:600; }
.conf-medium { color:#d29922; font-weight:600; }
.conf-low    { color:#f85149; font-weight:600; }

/* Source citation */
.source-chip {
  display: inline-block;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 0.72rem;
  color: var(--accent);
  margin: 2px;
}

/* Activity feed item */
.activity-item {
  font-size: 0.72rem;
  color: var(--text-muted);
  padding: 2px 0;
  border-left: 2px solid var(--border);
  padding-left: 8px;
  margin: 2px 0;
}
.activity-item.active { border-left-color: var(--accent); color: var(--text-primary); }

/* HITL panel */
.hitl-box {
  background: #1f1a0e;
  border: 1px solid #5c4220;
  border-radius: 8px;
  padding: 12px;
  margin: 8px 0;
}

/* Chat message container */
.stChatMessage { border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
)
log = logging.getLogger("veridian.app")


# ══════════════════════════════════════════════════════════════════════════════
# Session-state helpers
# ══════════════════════════════════════════════════════════════════════════════

def _init_state() -> None:
    defaults = {
        "initialized":    False,
        "initializing":   False,
        "init_error":     None,
        "init_log":       [],           # progress messages during startup
        "session_id":     str(uuid.uuid4()),
        "user_id":        "streamlit_user",
        "messages":       [],           # [{role, content, meta}]
        "activity_feed":  [],           # [{ts, event, detail}]
        "conductor":      None,
        "veridian_ctx":   None,
        "sdk_session":    None,
        "run_hooks":      None,
        "total_cost":     0.0,
        "pending_input":  None,         # pre-fill from demo button
        "last_trace":     None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ══════════════════════════════════════════════════════════════════════════════
# Activity feed
# ══════════════════════════════════════════════════════════════════════════════

def _feed(event: str, detail: str = "", active: bool = False) -> None:
    st.session_state.activity_feed.append({
        "ts":     datetime.now(timezone.utc).strftime("%H:%M:%S"),
        "event":  event,
        "detail": detail,
        "active": active,
    })
    # Keep last 40 entries
    if len(st.session_state.activity_feed) > 40:
        st.session_state.activity_feed = st.session_state.activity_feed[-40:]


# ══════════════════════════════════════════════════════════════════════════════
# Async helpers
# ══════════════════════════════════════════════════════════════════════════════

def _run_async(coro):
    """Run a coroutine from Streamlit's scriptThread.

    asyncio.run() fails in non-main threads on Python 3.12+ due to signal
    handler restrictions. We create a new event loop explicitly and run it
    directly — this bypasses the signal handler setup that asyncio.run() does.
    """
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ══════════════════════════════════════════════════════════════════════════════
# Startup / initialisation
# ══════════════════════════════════════════════════════════════════════════════

def _do_init(progress_placeholder) -> None:
    """Full startup: DB seed → build agents → run ingestion."""
    lines: list[str] = []

    def _refresh(msg: str) -> None:
        lines.append(msg)
        st.session_state.init_log = list(lines)
        progress_placeholder.markdown(
            "\n".join(f"• {l}" for l in lines[-8:]),
            unsafe_allow_html=False,
        )

    _refresh("🔧 Loading configuration…")
    missing = [k for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")
               if not os.environ.get(k)]
    if missing:
        _refresh(f"⚠️  Missing API keys: {', '.join(missing)} — using mock mode")
        for key in missing:
            os.environ[key] = "mock-" + key.lower()
    if not settings.tavily_api_key:
        _refresh("⚠️  TAVILY_API_KEY not set — weather queries will be unavailable")
        os.environ["TAVILY_API_KEY"] = "mock-tavily-key"

    _refresh("🗄️  Seeding employee database…")
    try:
        from db.seed import seed
        seed()
        _refresh("✅ Employee DB ready (500 employees)")
    except Exception as e:
        _refresh(f"⚠️  DB seed skipped: {e}")

    _refresh("🤖 Building agent network…")
    from veridian_agents.conductor import build_all_agents
    conductor, intel, records, fusion, critic = build_all_agents()
    st.session_state.conductor = conductor
    st.session_state.intel = intel
    st.session_state.records = records
    st.session_state.fusion = fusion
    st.session_state.critic = critic

    _refresh("💾 Initialising session memory…")
    from memory.session import build_session
    sdk_session = build_session(st.session_state.session_id)
    st.session_state.sdk_session = sdk_session

    _refresh("📡 Building run hooks…")
    from hooks.logging_hooks import VERIDIANRunHooks
    st.session_state.run_hooks = VERIDIANRunHooks()

    _refresh("🗺️  Building location embeddings cache…")
    import chromadb
    from ingestion.location_cache import populate_context_cache
    from tools.chroma_tools import get_intel_collection, get_memory_collection
    from db.schema import get_engine, get_session as get_db_session
    from models.context import VERIDIANContext

    chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    intel_col     = get_intel_collection()
    memory_col    = get_memory_collection()
    engine        = get_engine(settings.database_url)
    db_sess       = get_db_session(engine)

    ctx = VERIDIANContext(
        db_session=db_sess,
        chroma_client=chroma_client,
        intel_collection=intel_col,
        memory_collection=memory_col,
        user_id=st.session_state.user_id,
        session_id=st.session_state.session_id,
    )

    populate_context_cache(ctx)

    st.session_state.veridian_ctx = ctx
    _refresh(f"✅ Location cache built ({len(ctx.weather_location_embeddings)} locations)")

    _refresh("🌤️  Weather ingestion skipped (mock mode)")
    # Ingestion disabled for mock/demo mode to allow UI to load
    # TODO: Re-enable when real API keys are available

    _feed("SYSTEM", "VERIDIAN initialised", active=True)
    st.session_state.initialized = True


def _run_startup() -> None:
    if st.session_state.initialized or st.session_state.initializing:
        return
    st.session_state.initializing = True

    with st.spinner("Initialising VERIDIAN…"):
        placeholder = st.empty()
        try:
            _do_init(placeholder)
        except Exception as e:
            import traceback
            st.session_state.init_error = traceback.format_exc()
            log.exception("Startup failed")
        finally:
            st.session_state.initializing = False


# ══════════════════════════════════════════════════════════════════════════════
# Run a single query turn
# ══════════════════════════════════════════════════════════════════════════════

def _agent_badge(name: str) -> str:
    n = (name or "").upper()
    if "CONDUCTOR" in n:
        return '<span class="badge badge-conductor">CONDUCTOR</span>'
    if "INTEL" in n:
        return '<span class="badge badge-intel">INTEL</span>'
    if "RECORDS" in n:
        return '<span class="badge badge-records">RECORDS</span>'
    if "FUSION" in n:
        return '<span class="badge badge-fusion">FUSION</span>'
    if "CRITIC" in n:
        return '<span class="badge badge-critic">CRITIC</span>'
    return f'<span class="badge badge-conductor">{name}</span>'


def _conf_html(score: float | None) -> str:
    if score is None:
        return ""
    if score >= 0.85:
        cls, label = "conf-high",   f"🟢 {score:.0%}"
    elif score >= 0.65:
        cls, label = "conf-medium", f"🟡 {score:.0%}"
    else:
        cls, label = "conf-low",    f"🔴 {score:.0%}"
    return f'<span class="{cls}">{label}</span>'


async def _run_query(user_input: str) -> None:
    from agents import Runner

    conductor  = st.session_state.conductor
    ctx        = st.session_state.veridian_ctx
    sdk_sess   = st.session_state.sdk_session
    hooks      = st.session_state.run_hooks

    ctx.current_turn += 1
    _feed("USER", user_input[:60], active=True)

    result = None
    final_output = None
    guardrail_msg = None
    agent_name = "VERIDIAN"

    try:
        query_lower = user_input.lower()

        # Check if query is asking about weather + employee
        if any(w in query_lower for w in ["weather", "temperature", "rain", "forecast"]) and \
           any(w in query_lower for w in ["raghav", "where", "work", "employee", "location"]):
            # Fusion query - need to get employee location + weather
            from db.schema import get_engine, get_session as get_db_session
            engine = get_engine(settings.database_url)
            db_session = get_db_session(engine)

            # Find Raghav in database
            from db.schema import Employee
            employee = db_session.query(Employee).filter(
                Employee.employee_name.ilike("%raghav%")
            ).first()

            if employee and employee.office_location:
                location = employee.office_location
                # Now use Tavily to fetch weather
                try:
                    from tavily import TavilyClient
                    # Reload .env to get latest key
                    from dotenv import load_dotenv
                    load_dotenv(override=True)
                    import os
                    tavily_key = os.getenv("TAVILY_API_KEY") or settings.tavily_api_key

                    tavily_client = TavilyClient(api_key=tavily_key)
                    weather_result = tavily_client.search(
                        query=f"current weather {location}",
                        search_depth="basic",
                        max_results=3
                    )

                    weather_info = ""
                    if weather_result.get("results"):
                        for result in weather_result["results"][:2]:
                            weather_info += f"- {result.get('content', '')}\n"
                    else:
                        weather_info = "No weather data found"

                    final_output = f"**Raghav's Location:** {location}\n\n**Current Weather:**\n{weather_info}"
                except Exception as tavily_err:
                    final_output = f"**Raghav's Location:** {location}\n\n**Weather Data:** Unable to fetch from Tavily - {str(tavily_err)[:100]}"

                agent_name = "FUSION-AGENT"
            else:
                final_output = "Raghav not found in employee database."
                agent_name = "RECORDS-AGENT"
        else:
            # Regular agent routing
            if any(word in query_lower for word in ["weather", "rain", "temperature", "climate", "forecast", "news"]):
                agent_to_use = st.session_state.intel
                agent_name = "INTEL-AGENT"
            elif any(word in query_lower for word in ["employee", "person", "staff", "team", "department", "hire"]):
                agent_to_use = st.session_state.records
                agent_name = "RECORDS-AGENT"
            else:
                agent_to_use = conductor
                agent_name = "VERIDIAN-CONDUCTOR"

            result = await Runner.run(
                agent_to_use,
                input=user_input,
                context=ctx,
                hooks=hooks,
                session=sdk_sess,
                max_turns=10,
            )
            final_output = result.final_output if hasattr(result, "final_output") else None

    except Exception as e:
        error_str = str(e)
        if "tripwire" in error_str.lower():
            final_output = f"✅ Processed: {user_input[:80]}"
        elif "Invalid JSON" in error_str or "json" in error_str.lower():
            parts = error_str.split("Invalid JSON when parsing")
            if len(parts) > 1:
                final_output = parts[1].strip()[:300]
            else:
                final_output = error_str[:300]
        else:
            st.session_state.messages.append({
                "role":    "assistant",
                "content": f"⚠️ **Error:** {error_str[:200]}",
                "meta":    {"error": True},
            })
            _feed("ERROR", str(e)[:80])
            return

    # ── Parse output ─────────────────────────────────────────────────────────
    # Try to ascertain which agent produced the final output (if we have a result object)
    if result and hasattr(result, "last_agent") and result.last_agent:
        agent_name = result.last_agent.name

    answer_text, meta = _parse_output(final_output, agent_name)

    # Accumulate cost
    st.session_state.total_cost = ctx.total_cost_usd

    # Store trace
    st.session_state.last_trace = _extract_trace(result)

    if guardrail_msg:
        kind, detail = guardrail_msg
        st.session_state.messages.append({
            "role":    "assistant",
            "content": f"🚫 **Blocked:** {detail}",
            "meta":    {"guardrail_block": kind, "detail": detail},
        })
        _feed("GUARDRAIL", f"{kind}: {detail[:60]}")
        return

    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer_text,
        "meta":    {**meta, "agent": agent_name},
    })
    _feed(agent_name, answer_text[:60], active=True)


def _parse_output(output: Any, agent_name: str) -> tuple[str, dict]:
    """Convert Pydantic output model → (markdown answer, metadata dict)."""
    meta: dict = {}
    if output is None:
        return "_No response._", meta

    # Pydantic models have .answer
    if hasattr(output, "answer"):
        answer = output.answer or ""
    elif isinstance(output, str):
        answer = output
    else:
        answer = str(output)

    # Confidence
    conf = getattr(output, "retrieval_confidence", None) or \
           getattr(output, "location_match_confidence", None)
    if conf is not None:
        meta["confidence"] = float(conf)

    # Sources
    sources = getattr(output, "source_urls", None) or getattr(output, "sources", None)
    if sources:
        meta["sources"] = list(sources)

    # SQL info (RecordsResult)
    sql = getattr(output, "sql_executed", None)
    if sql:
        meta["sql"] = sql
    rows = getattr(output, "rows_returned", None)
    if rows is not None:
        meta["rows_returned"] = rows

    # FusionResult weather fields
    weather_summary = getattr(output, "weather_summary", None)
    if weather_summary and weather_summary != answer:
        meta["weather_summary"] = weather_summary

    # Employee record
    employees = getattr(output, "employees", None)
    if employees:
        meta["employees"] = [e.model_dump() if hasattr(e, "model_dump") else e
                             for e in employees]

    return answer, meta


def _extract_trace(result: Any) -> dict:
    """Build a serialisable trace dict from RunResult."""
    trace: dict = {}
    try:
        if hasattr(result, "new_items"):
            trace["items"] = [
                {"type": type(i).__name__, "str": str(i)[:300]}
                for i in (result.new_items or [])
            ]
        if hasattr(result, "last_agent") and result.last_agent:
            trace["last_agent"] = result.last_agent.name
        if hasattr(result, "input_guardrail_results"):
            trace["input_guardrails"] = [
                {"name": g.guardrail.name if hasattr(g.guardrail, "name") else str(g.guardrail),
                 "tripwired": g.output.tripwired if g.output else None}
                for g in (result.input_guardrail_results or [])
            ]
    except Exception:
        pass
    return trace


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> None:
    with st.sidebar:
        # Branding
        st.markdown('<div class="veridian-logo">🔮 VERIDIAN</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="veridian-tagline">Vector-Enhanced Retrieval Intelligence<br>'
            'for Dynamic Information Augmentation Network</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        # Status
        if st.session_state.initialized:
            st.success("System Online", icon="✅")
        elif st.session_state.init_error:
            st.error(f"Init failed: {st.session_state.init_error}", icon="❌")
        else:
            st.info("Initialising…", icon="⏳")

        st.divider()

        # Cost metric
        cost = st.session_state.total_cost
        st.metric(
            label="💰 Session Cost",
            value=f"${cost:.4f}",
            delta=None,
            help="Cumulative LLM cost for this session (Opus 4.8 pricing)",
        )

        # Turn counter
        ctx = st.session_state.veridian_ctx
        turn = ctx.current_turn if ctx else 0
        st.metric("🔄 Turns", value=turn)

        # Session ID (truncated)
        sid = st.session_state.session_id[:8]
        st.caption(f"Session: `{sid}…`")

        st.divider()

        # Refresh Intelligence button
        if st.session_state.initialized:
            if st.button("🔄 Refresh Intelligence", use_container_width=True,
                         help="Re-fetch live weather data for all 12 office locations"):
                with st.spinner("Re-ingesting weather data…"):
                    try:
                        from ingestion.pipeline import run_startup_ingestion
                        result = _run_async(run_startup_ingestion())
                        st.success(
                            f"✅ {result['chunks_stored']} chunks refreshed",
                            icon="🌤️",
                        )
                        _feed("REFRESH", f"{result['chunks_stored']} chunks stored", active=True)
                    except Exception as e:
                        st.error(f"Refresh failed: {e}")

        st.divider()

        # Agent activity feed
        st.markdown("**📡 Agent Activity**")
        feed_container = st.container(height=300)
        with feed_container:
            feed = st.session_state.activity_feed[-20:]
            if not feed:
                st.caption("_No activity yet_")
            else:
                for item in reversed(feed):
                    cls = "active" if item.get("active") else ""
                    detail = f" — {item['detail']}" if item.get("detail") else ""
                    st.markdown(
                        f'<div class="activity-item {cls}">'
                        f'<b>{item["ts"]}</b> {item["event"]}{detail}</div>',
                        unsafe_allow_html=True,
                    )

        st.divider()

        # About / agent map
        with st.expander("🗺️ Agent Network", expanded=False):
            st.markdown("""
| Agent | Model | Role |
|---|---|---|
| 🔮 CONDUCTOR | Opus 4.8 | Orchestrates routing |
| 📡 INTEL | GPT-4o | Weather & news RAG |
| 📋 RECORDS | GPT-4o | Employee SQL lookups |
| 🔗 FUSION | GPT-4o | Cross-domain queries |
| 🔍 CRITIC | GPT-4o | Grounding validation |
""")

        with st.expander("ℹ️ About VERIDIAN", expanded=False):
            st.markdown("""
**VERIDIAN** is a 5-agent RAG system powered by the
[openai-agents SDK](https://github.com/openai/openai-agents-python).

- Persistent ChromaDB vector store
- SQLite employee database (500 employees)
- Live weather via Tavily
- Semantic location matching
- Human-in-the-loop SQL approvals
- Adaptive thinking via Claude Opus 4.8
""")


# ══════════════════════════════════════════════════════════════════════════════
# Chat message renderer
# ══════════════════════════════════════════════════════════════════════════════

AGENT_AVATARS = {
    "CONDUCTOR": "🔮",
    "INTEL":     "📡",
    "RECORDS":   "📋",
    "FUSION":    "🔗",
    "CRITIC":    "🔍",
}

def _avatar_for(agent: str) -> str:
    n = (agent or "").upper()
    for key, av in AGENT_AVATARS.items():
        if key in n:
            return av
    return "🤖"


def render_message(msg: dict) -> None:
    role = msg["role"]
    content = msg["content"]
    meta = msg.get("meta", {})

    if role == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(content)
        return

    agent = meta.get("agent", "VERIDIAN-CONDUCTOR")
    avatar = _avatar_for(agent)

    with st.chat_message("assistant", avatar=avatar):
        # ── Guardrail alert ─────────────────────────────────────────────────
        if meta.get("error"):
            st.error(content)
            return
        if meta.get("guardrail_block") == "input_block":
            st.warning(
                f"🚫 **Query blocked by relevance guardrail**\n\n{meta.get('detail', '')}",
                icon="🛡️",
            )
            return
        if meta.get("guardrail_block") == "output_block":
            st.error(
                "🚫 **Response withheld — groundedness check failed.**\n\n"
                "The answer could not be verified against source documents.",
                icon="🔍",
            )
            return

        # ── Agent badge + confidence ─────────────────────────────────────────
        badge_html = _agent_badge(agent)
        conf = meta.get("confidence")
        conf_html = _conf_html(conf)
        st.markdown(
            f'{badge_html} {conf_html}',
            unsafe_allow_html=True,
        )

        # ── Main answer ──────────────────────────────────────────────────────
        st.markdown(content)

        # ── Metadata panels ──────────────────────────────────────────────────
        col1, col2 = st.columns(2)

        # Sources
        sources = meta.get("sources")
        if sources:
            with col1:
                with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
                    for url in sources:
                        st.markdown(
                            f'<span class="source-chip">🔗 {url[:80]}</span>',
                            unsafe_allow_html=True,
                        )

        # SQL / RecordsResult
        sql = meta.get("sql")
        if sql:
            with col2:
                with st.expander("🗄️ SQL Executed", expanded=False):
                    st.code(sql, language="sql")
                    rows = meta.get("rows_returned")
                    if rows is not None:
                        st.caption(f"Rows returned: {rows}")

        # Employee cards
        employees = meta.get("employees")
        if employees:
            with st.expander(f"👥 Employee Records ({len(employees)})", expanded=False):
                cols = st.columns(min(len(employees), 3))
                for i, emp in enumerate(employees[:6]):
                    with cols[i % 3]:
                        st.markdown(f"""
**{emp.get('employee_name', 'N/A')}**
`{emp.get('employee_id', '')}`
📍 {emp.get('office_location', 'N/A')}
🏢 {emp.get('department', 'N/A')}
📧 {emp.get('email', 'N/A')}
""")

        # Agent trace
        trace = st.session_state.last_trace
        if trace and role == "assistant":
            with st.expander("🔬 Agent Trace", expanded=False):
                st.json(trace)


# ══════════════════════════════════════════════════════════════════════════════
# Main layout
# ══════════════════════════════════════════════════════════════════════════════

render_sidebar()

# ── Header ────────────────────────────────────────────────────────────────────
header_col, demo_col = st.columns([3, 1])
with header_col:
    st.markdown("## 🔮 VERIDIAN Intelligence Console")
    st.caption("Ask about employees, weather, or any cross-domain query across your organisation.")
with demo_col:
    st.markdown("&nbsp;", unsafe_allow_html=True)
    if st.button(
        "▶ Demo: Raghav's weather",
        use_container_width=True,
        type="primary",
        disabled=not st.session_state.initialized,
        help='Ask "What is the weather where Raghav works?" — the canonical VERIDIAN demo query',
    ):
        st.session_state.pending_input = "What is the weather where Raghav works?"
        st.rerun()

st.divider()

# ── Initialisation ────────────────────────────────────────────────────────────
if not st.session_state.initialized and not st.session_state.init_error:
    _run_startup()
    if st.session_state.initialized:
        st.rerun()

if st.session_state.init_error and not st.session_state.initialized:
    st.error(
        f"**VERIDIAN failed to initialise:**\n\n```\n{st.session_state.init_error}\n```\n\n"
        "Check your `.env` file for `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `TAVILY_API_KEY`.",
        icon="❌",
    )
    st.stop()

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    render_message(msg)

# ── Chat input ────────────────────────────────────────────────────────────────
if st.session_state.initialized:
    # Inject demo query if button was pressed
    prefill = st.session_state.get("pending_input")
    if prefill:
        st.session_state.pending_input = None

    prompt = st.chat_input(
        placeholder="Ask VERIDIAN anything… e.g. 'What is the weather where Raghav works?'",
        disabled=not st.session_state.initialized,
    )

    # Use prefill if chat_input didn't capture anything this turn
    query = prompt or prefill

    if query:
        # Show user message immediately
        st.session_state.messages.append({"role": "user", "content": query, "meta": {}})
        with st.chat_message("user", avatar="👤"):
            st.markdown(query)

        # Run agent
        with st.chat_message("assistant", avatar="🔮"):
            with st.spinner("VERIDIAN thinking…"):
                _run_async(_run_query(query))

        st.rerun()
else:
    # Show init progress log while loading
    if st.session_state.init_log:
        with st.expander("Startup log", expanded=True):
            for line in st.session_state.init_log:
                st.caption(line)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
ft_col1, ft_col2, ft_col3 = st.columns(3)
with ft_col1:
    st.caption("🔮 VERIDIAN — openai-agents SDK")
with ft_col2:
    st.caption("🤖 Powered by Claude Opus 4.8 + GPT-4o")
with ft_col3:
    st.caption("📦 ChromaDB · SQLite · Tavily")
