import streamlit as st
from datetime import datetime
from pathlib import Path
from pipeline import VoiceAgentPipeline

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ───────────────── PAGE CONFIG ─────────────────

st.set_page_config(
    page_title="VoiceAgent",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────── STYLES ─────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

:root {
    --accent-blue:   #60a5fa;
    --accent-green:  #34d399;
    --accent-purple: #c084fc;
    --accent-amber:  #fbbf24;
    --accent-pink:   #f472b6;
    --bg-app:        #0a0f1e;
    --border:        rgba(255,255,255,0.07);
    --text:          #e2e8f0;
    --text-muted:    #64748b;
    --font-ui:       'Plus Jakarta Sans', sans-serif;
    --font-mono:     'IBM Plex Mono', monospace;
}

*, *::before, *::after { box-sizing: border-box; }

.stApp {
    background-color: var(--bg-app);
    background-image:
        radial-gradient(ellipse 80% 50% at 10% 0%, rgba(37,99,235,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 100%, rgba(16,185,129,0.08) 0%, transparent 60%);
    color: var(--text);
    font-family: var(--font-ui);
}

[data-testid="stSidebar"] {
    background: linear-gradient(175deg, #0d1526 0%, #060d1a 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { font-family: var(--font-ui) !important; }

h1, h2, h3, h4 {
    font-family: var(--font-ui) !important;
    letter-spacing: -0.02em !important;
    color: var(--text) !important;
}
h1 { font-weight: 700 !important; font-size: 1.7rem !important; }
h3 { font-weight: 600 !important; color: var(--text-muted) !important; font-size: 0.95rem !important; }

/* ── USER bubble ── */
.msg-user {
    display: flex;
    gap: 10px;
    margin: 14px 0 6px 0;
    align-items: flex-start;
}
.msg-user .av {
    width: 30px; height: 30px; min-width: 30px;
    border-radius: 50%;
    background: rgba(96,165,250,0.12);
    border: 1px solid rgba(96,165,250,0.28);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.78rem;
}
.msg-user .bbl {
    background: rgba(96,165,250,0.08);
    border: 1px solid rgba(96,165,250,0.16);
    border-radius: 4px 12px 12px 12px;
    padding: 11px 16px;
    font-size: 0.93rem;
    line-height: 1.65;
    max-width: 85%;
    color: #cbd5e1;
}

/* ── AGENT bubble ── */
.msg-agent {
    display: flex;
    gap: 10px;
    margin: 6px 0 14px 0;
    align-items: flex-start;
}
.msg-agent .av {
    width: 30px; height: 30px; min-width: 30px;
    border-radius: 50%;
    background: rgba(52,211,153,0.10);
    border: 1px solid rgba(52,211,153,0.22);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.78rem;
}
.msg-agent .bbl {
    background: rgba(15,23,42,0.55);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px 4px 12px 12px;
    padding: 12px 16px;
    font-size: 0.93rem;
    line-height: 1.7;
    max-width: 90%;
    color: #cbd5e1;
    white-space: pre-wrap;
}

/* ── Badge ── */
.badge {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 9px;
    border-radius: 99px;
    font-size: 0.68rem;
    font-weight: 600;
    font-family: var(--font-mono);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.badge-create   { background: rgba(96,165,250,.10);  color: var(--accent-blue);   border: 1px solid rgba(96,165,250,.2);  }
.badge-code     { background: rgba(192,132,252,.10); color: var(--accent-purple); border: 1px solid rgba(192,132,252,.2); }
.badge-sum      { background: rgba(251,191,36,.10);  color: var(--accent-amber);  border: 1px solid rgba(251,191,36,.2);  }
.badge-chat     { background: rgba(52,211,153,.10);  color: var(--accent-green);  border: 1px solid rgba(52,211,153,.2);  }
.badge-compound { background: rgba(244,114,182,.10); color: var(--accent-pink);   border: 1px solid rgba(244,114,182,.2); }

/* ── Code card ── */
.code-card-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 14px;
    background: #161b27;
    border: 1px solid rgba(255,255,255,0.09);
    border-bottom: none;
    border-radius: 10px 10px 0 0;
    margin-bottom: 0 !important;
}
.code-dots { display: flex; gap: 5px; }
.code-dot { width: 10px; height: 10px; border-radius: 50%; }
.dot-r { background: #ff5f56; }
.dot-y { background: #ffbd2e; }
.dot-g { background: #27c93f; }
.code-fname {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: #475569;
}
.code-lang {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    color: #334155;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.code-card-hdr + div [data-testid="stCode"],
.code-card-hdr + div [data-testid="stCode"] > div {
    border-radius: 0 0 10px 10px !important;
    border-top: none !important;
    margin-top: 0 !important;
}
.code-card-hdr + div [data-testid="stCode"] pre {
    border-radius: 0 0 10px 10px !important;
    background: #0d1117 !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-top: none !important;
    max-height: none !important;
    overflow-y: visible !important;
    white-space: pre !important;
    word-break: normal !important;
}

.code-card-hdr + div { margin-top: 0 !important; }

/* ── Floating bar ── */
.floating-bar {
    position: fixed;
    bottom: 18px;
    left: 300px;
    right: 18px;
    padding: 10px 14px;
    border-radius: 14px;
    background: rgba(10,15,30,0.92);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(96,165,250,0.13);
    box-shadow: 0 0 0 1px rgba(0,0,0,0.4), 0 8px 40px rgba(0,0,0,0.6);
    z-index: 999;
}
.chat-spacer { height: 90px; }

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 64px 20px;
}
.empty-state .icon { font-size: 3rem; margin-bottom: 14px; }
.empty-state p { font-size: 0.9rem; color: #1e293b; }

/* ── Textarea input (floating bar) ── */
.stTextArea textarea {
    background: rgba(15,23,42,0.7) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: var(--font-ui) !important;
    font-size: 0.9rem !important;
    line-height: 1.55 !important;
    resize: none !important;
    overflow-y: hidden !important;
    min-height: 44px !important;
    max-height: 300px !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    padding: 10px 12px !important;
    box-sizing: border-box !important;
}
.stTextArea textarea:focus {
    border-color: rgba(96,165,250,0.45) !important;
    box-shadow: 0 0 0 3px rgba(96,165,250,0.07) !important;
    outline: none !important;
}
.stTextArea > div { gap: 0 !important; }

/* ── Buttons ── */
.stButton > button {
    border-radius: 8px !important;
    font-family: var(--font-ui) !important;
    font-weight: 600 !important;
    transition: all 0.15s !important;
}
.stButton > button:hover { transform: translateY(-1px) !important; }

.stDownloadButton > button {
    background: rgba(96,165,250,0.08) !important;
    border: 1px solid rgba(96,165,250,0.24) !important;
    color: var(--accent-blue) !important;
    border-radius: 8px !important;
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    transition: all 0.15s !important;
}
.stDownloadButton > button:hover {
    background: rgba(96,165,250,0.17) !important;
    border-color: rgba(96,165,250,0.44) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(96,165,250,0.13) !important;
}

[data-testid="stExpander"] {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
[data-testid="stToggle"] { accent-color: var(--accent-blue); }
[data-testid="stStatusWidget"] {
    background: rgba(10,15,30,0.9) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(96,165,250,0.18); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: rgba(96,165,250,0.34); }

</style>
""", unsafe_allow_html=True)

# ── Auto-grow textarea via JS (injected once) ──
st.markdown("""
<script>
(function() {
    function autoGrow(el) {
        el.style.height = 'auto';
        el.style.height = Math.min(el.scrollHeight, 300) + 'px';
    }
    function attachToAll() {
        document.querySelectorAll('.stTextArea textarea').forEach(function(ta) {
            if (ta.dataset.autoGrow) return;
            ta.dataset.autoGrow = '1';
            ta.style.overflow = 'hidden';
            ta.addEventListener('input', function() { autoGrow(this); });
            autoGrow(ta);
        });
    }
    attachToAll();
    new MutationObserver(attachToAll).observe(document.body, { childList: true, subtree: true });
})();
</script>
""", unsafe_allow_html=True)

# ───────────────── SESSION STATE ─────────────────

if "pipeline" not in st.session_state:
    st.session_state.pipeline = VoiceAgentPipeline()

if "chat_context" not in st.session_state:
    st.session_state.chat_context = []

if "history" not in st.session_state:
    st.session_state.history = []

if "chat_input" not in st.session_state:
    st.session_state.chat_input = ""

if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

if "input_counter" not in st.session_state:
    st.session_state.input_counter = 0

if "audio_counter" not in st.session_state:
    st.session_state.audio_counter = 0


pipeline: VoiceAgentPipeline = st.session_state.pipeline

# ───────────────── HELPERS ─────────────────

def get_language(file_path: str | None, file_content: str | None = None) -> str:
    lang_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".jsx": "jsx", ".tsx": "tsx", ".html": "html", ".css": "css",
        ".sh": "bash", ".bash": "bash", ".json": "json",
        ".yaml": "yaml", ".yml": "yaml", ".md": "markdown",
        ".sql": "sql", ".rs": "rust", ".go": "go", ".cpp": "cpp",
        ".c": "c", ".java": "java", ".rb": "ruby", ".php": "php",
        ".r": "r", ".kt": "kotlin", ".swift": "swift",
    }
    if file_path:
        ext = Path(file_path).suffix.lower()
        if ext in lang_map:
            return lang_map[ext]
    if file_content:
        s = file_content.lstrip()[:80].lower()
        if any(s.startswith(k) for k in ("def ", "import ", "class ", "#!")):
            return "python"
        if any(k in s for k in ("function ", "const ", "let ", "var ")):
            return "javascript"
        if s.startswith("<!doctype") or s.startswith("<html"):
            return "html"
        if s.startswith("{") or s.startswith("["):
            return "json"
    return "text"


def resolve_file_content(file_path: str | None, fallback: str) -> tuple[str, str | None]:
    if file_path:
        p = Path(file_path)
        if p.exists() and p.is_file():
            try:
                return p.read_text(encoding="utf-8", errors="replace"), p.name
            except Exception:
                pass
        name = p.name
    else:
        name = None

    if fallback and fallback.strip():
        return fallback, name or "output.txt"

    return "", name


def render_code_card(code: str, language: str, filename: str | None = None):
    fname = filename or f"output.{language}"
    st.markdown(f"""
    <div class="code-card-hdr">
        <div class="code-dots">
            <div class="code-dot dot-r"></div>
            <div class="code-dot dot-y"></div>
            <div class="code-dot dot-g"></div>
        </div>
        <span class="code-fname">&#128196; {fname}</span>
        <span class="code-lang">{language}</span>
    </div>
    """, unsafe_allow_html=True)
    st.code(code, language=language, line_numbers=True)


def get_mime_type(file_path: str | None) -> str:
    """
    BUG FIX: Return correct MIME type based on file extension.
    Previously all downloads used 'text/plain' or 'application/pdf' arbitrarily,
    causing PDFs to open inline in the browser instead of downloading,
    and binary files to be served with wrong type.
    """
    if not file_path:
        return "application/octet-stream"
    ext = Path(file_path).suffix.lower()
    mime_map = {
        ".pdf":  "application/pdf",
        ".py":   "text/x-python",
        ".js":   "text/javascript",
        ".ts":   "text/typescript",
        ".html": "text/html",
        ".css":  "text/css",
        ".txt":  "text/plain",
        ".md":   "text/markdown",
        ".sh":   "text/x-sh",
        ".json": "application/json",
        ".yaml": "text/yaml",
        ".yml":  "text/yaml",
        ".cpp":  "text/x-c++src",
        ".c":    "text/x-csrc",
        ".java": "text/x-java",
        ".zip":  "application/zip",
    }
    return mime_map.get(ext, "application/octet-stream")


# ───────────────── SIDEBAR ─────────────────

with st.sidebar:
    st.markdown("## 🎙️ VoiceAgent")
    st.caption("Local Voice Controlled AI")
    st.divider()

    confirm_files = st.toggle("Human-in-loop confirm", value=True)

    st.divider()
    st.markdown("### 🧠 Supported Intents")
    intents_info = {
        "📄 create_file":  "Create a new file or folder",
        "💻 write_code":   "Generate & save code",
        "📋 summarize":    "Summarise text (optionally save)",
        "💬 general_chat": "Open-ended Q&A",
        "⚡ compound":     "Multiple actions at once",
    }
    for label, desc in intents_info.items():
        st.caption(f"**{label}** — {desc}")

    st.divider()

    st.markdown("### 📁 Output Files")
    output_files = (
        sorted(OUTPUT_DIR.iterdir(), key=lambda f: f.stat().st_mtime, reverse=True)
        if OUTPUT_DIR.exists() else []
    )
    if output_files:
        for f in output_files[:8]:
            if f.is_file() and f.name != "output.zip":
                with open(f, "rb") as fh:
                    st.download_button(
                        label=f"⬇ {f.name}",
                        data=fh.read(),
                        file_name=f.name,
                        # BUG FIX: use correct mime type per file
                        mime=get_mime_type(str(f)),
                        key=f"side_dl_{f.name}_{f.stat().st_mtime}",
                        use_container_width=True,
                    )
        if st.button("⬇ Download All (ZIP)", use_container_width=True):
            zip_path = pipeline.zip_output()
            with open(zip_path, "rb") as fh:
                st.download_button(
                    "⬇ output.zip",
                    data=fh.read(),
                    file_name="output.zip",
                    mime="application/zip",
                    key="zip_dl",
                )
    else:
        st.caption("No files yet.")

    st.divider()
    st.markdown("### 📜 History")
    for item in reversed(st.session_state.history[-8:]):
        intent_clean = item['intent'].replace(".arrow_down_", "")
        with st.expander(f"{item['time']} · {intent_clean}"):
            st.caption(item["text"][:120] + ("…" if len(item["text"]) > 120 else ""))

    if st.button("🗑 Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.chat_context = []
        st.session_state.chat_input = ""
        st.rerun()


# ───────────────── MAIN CHAT ─────────────────

st.title("🎙️ VoiceAgent")
st.markdown("### 💬 Conversation")

BADGE_MAP = {
    "create_file":  ("📄 create_file",  "badge-create"),
    "write_code":   ("💻 write_code",   "badge-code"),
    "summarize":    ("📋 summarize",    "badge-sum"),
    "general_chat": ("💬 general_chat", "badge-chat"),
    "compound":     ("⚡ compound",     "badge-compound"),
}

if not st.session_state.chat_context:
    st.markdown("""
    <div class="empty-state">
        <div class="icon">🎙️</div>
        <p>Type a command or record your voice to get started.</p>
    </div>
    """, unsafe_allow_html=True)

for msg in st.session_state.chat_context[-30:]:

    if msg["role"] == "user":
        st.markdown(f"""
        <div class="msg-user">
            <div class="av">👤</div>
            <div class="bbl">{msg['content']}</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        intent_key  = msg.get("intent", "general_chat")
        raw_content = msg.get("file_content") or ""
        file_path   = msg.get("file_path")
        content     = msg.get("content") or ""

        badge_label, badge_cls = BADGE_MAP.get(intent_key, ("🤖 response", "badge-chat"))
        st.markdown(f"<span class='badge {badge_cls}'>{badge_label}</span>", unsafe_allow_html=True)

        # ── COMPOUND: render each sub-task separately ──
        if intent_key == "compound" and msg.get("all_results"):
            for i, sub_res in enumerate(msg["all_results"]):
                sub_intent  = sub_res.get("intent", "general_chat")
                sub_fp      = sub_res.get("file_path")
                sub_fc      = sub_res.get("file_content") or ""
                sub_output  = sub_res.get("output", "")

                sub_badge_label, sub_badge_cls = BADGE_MAP.get(sub_intent, ("🤖 response", "badge-chat"))
                st.markdown(
                    f"<span class='badge {sub_badge_cls}' style='margin-top:10px'>"
                    f"Task {i+1} · {sub_badge_label}</span>",
                    unsafe_allow_html=True,
                )

                actual_code, actual_name = resolve_file_content(sub_fp, sub_fc)

                if sub_intent in ("write_code", "create_file", "summarize") and actual_code:
                    lang = get_language(sub_fp, actual_code)
                    render_code_card(actual_code, lang, actual_name)
                    dl_name = actual_name or f"output_{i}.{lang}"
                    st.download_button(
                        label=f"⬇  Download  {dl_name}",
                        data=actual_code.encode("utf-8"),
                        file_name=dl_name,
                        mime=get_mime_type(sub_fp) if sub_fp else "text/plain",
                        key=f"compound_dl_{id(msg)}_{i}",
                    )
                elif sub_fp:
                    p = Path(sub_fp)
                    if p.exists() and p.is_dir():
                        p = Path(pipeline.zip_output())
                    if p.exists() and p.is_file():
                        with open(p, "rb") as fh:
                            st.download_button(
                                f"⬇  Download  {p.name}",
                                data=fh.read(),
                                file_name=p.name,
                                # BUG FIX: was hardcoded "application/octet-stream", now dynamic
                                mime=get_mime_type(str(p)),
                                key=f"compound_dl_other_{id(msg)}_{i}",
                            )
                else:
                    # plain text output (general_chat / summarize without save)
                    st.markdown(f"""
                    <div class="msg-agent">
                        <div class="av">🤖</div>
                        <div class="bbl">{sub_output}</div>
                    </div>
                    """, unsafe_allow_html=True)
            # spacer between compound block and next message
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            continue

        actual_code, actual_name = resolve_file_content(file_path, raw_content)

        if intent_key in ("write_code", "create_file", "summarize") and actual_code:
            lang = get_language(file_path, actual_code)

            if content:
                st.markdown(f"""
                <div class="msg-agent">
                    <div class="av">🤖</div>
                    <div class="bbl">{content}</div>
                </div>
                """, unsafe_allow_html=True)

            render_code_card(actual_code, lang, actual_name)

            dl_name = actual_name or f"output.{lang}"
            st.download_button(
                label=f"⬇  Download  {dl_name}",
                data=actual_code.encode("utf-8"),
                file_name=dl_name,
                # BUG FIX: use correct mime instead of always "text/plain"
                mime=get_mime_type(file_path) if file_path else "text/plain",
                key=f"dl_{id(msg)}",
            )

        else:
            st.markdown(f"""
            <div class="msg-agent">
                <div class="av">🤖</div>
                <div class="bbl">{content}</div>
            </div>
            """, unsafe_allow_html=True)

            if file_path and intent_key in ("create_file", "write_letter", "create_folder", "summarize"):
                p = Path(file_path)
                if p.exists() and p.is_dir():
                    file_path = pipeline.zip_output()
                    p = Path(file_path)
                if p.exists() and p.is_file():
                    with open(p, "rb") as fh:
                        st.download_button(
                            f"⬇  Download  {p.name}",
                            data=fh.read(),
                            file_name=p.name,
                            # BUG FIX: was always "application/pdf" even for .txt files!
                            # Now correctly detects PDF vs txt vs other types.
                            mime=get_mime_type(str(p)),
                            key=f"dl_other_{p.name}_{id(msg)}",
                        )

st.markdown("<div class='chat-spacer'></div>", unsafe_allow_html=True)


# ───────────────── PENDING CONFIRM ─────────────────

if st.session_state.pending_action:
    pa = st.session_state.pending_action
    st.warning(
        f"⚠️ Confirm **{pa['intent']}** operation"
        + (f" → `{pa.get('filename')}`" if pa.get("filename") else "")
    )
    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button("✅ Confirm & Execute", use_container_width=True):
            result = pipeline.execute_action(
                {
                    **pa,
                    "context": st.session_state.chat_context[-10:],
                },
                confirmed=True,
            )
            _reply        = result.get("output", result.get("message", "Done."))
            _file_path    = result.get("file_path")
            _file_content = result.get("file_content") or ""
            _all_results  = result.get("all_results")

            if _file_path and not _file_content:
                _p = Path(_file_path)
                if _p.exists() and _p.is_file():
                    try:
                        _file_content = _p.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        pass

            st.session_state.chat_context.append({
                "role":         "assistant",
                "content":      _reply,
                "intent":       pa["intent"],
                "file_path":    _file_path,
                "file_content": _file_content,
                "all_results":  _all_results,
            })
            clean_intent = pa["intent"].replace(".arrow_down_", "")

            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M"),
                "intent": clean_intent,
                "text": pa.get("transcript", ""),
            })
            st.session_state.pending_action = None
            st.session_state.chat_input = ""
            st.session_state.input_counter += 1
            st.session_state.audio_counter += 1
            st.rerun()

    with c2:
        if st.button("❌ Cancel", use_container_width=True):
            st.session_state.chat_context.append({
                "role":    "assistant",
                "content": "Operation cancelled.",
                "intent":  "general_chat",
            })
            st.session_state.pending_action = None
            st.session_state.chat_input = ""
            st.session_state.input_counter += 1
            st.session_state.audio_counter += 1
            st.rerun()

    with c3:
        st.markdown(
            "<div style='padding-top:8px; color:#334155; font-size:0.7rem; text-align:center;'>confirm<br>before execute</div>",
            unsafe_allow_html=True,
        )
        last_file = st.session_state.get("last_file")
        if last_file:
            p = Path(last_file)
            if p.is_dir():
                zip_path = pipeline.zip_output()
                p = Path(zip_path)
            if p.exists():
                with open(p, "rb") as fh:
                    st.download_button(
                        "⬇ Download Current File",
                        data=fh.read(),
                        file_name=p.name,
                        mime=get_mime_type(str(p)),
                        use_container_width=True,
                        key="zip_dl_confirm",
                    )


# ───────────────── FLOATING INPUT BAR ─────────────────

st.markdown("<div class='floating-bar'>", unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 12, 2])

with c1:
    with st.popover("🎤"):
        mic_audio = st.audio_input("Record voice", key=f"mic_{st.session_state.audio_counter}")

with c2:
    with st.popover("📎"):
        uploaded_audio = st.file_uploader(
            "Audio file",
            type=["wav", "mp3", "m4a", "ogg", "flac"],
            key=f"audio_upload_{st.session_state.audio_counter}",
        )

with c3:
    st.markdown(
        "<div style='padding-top:8px; color:#1e293b; font-size:0.7rem; text-align:center;'>audio<br>input</div>",
        unsafe_allow_html=True,
    )

with c4:
    prompt = st.text_area(
        "chat",
        placeholder="Ask anything or give a command…",
        label_visibility="collapsed",
        key=f"chat_input_{st.session_state.input_counter}",
        height=68,
        max_chars=4000,
    )

with c5:
    send = st.button("➤", use_container_width=True, help="Send (or press Ctrl+Enter)")

st.markdown("</div>", unsafe_allow_html=True)


# ───────────────── RESOLVE AUDIO ─────────────────

audio_bytes = None

if not (prompt and prompt.strip()):
    if mic_audio is not None:
        audio_bytes = mic_audio.read() if hasattr(mic_audio, "read") else bytes(mic_audio)

    if audio_bytes is None and uploaded_audio is not None:
        audio_bytes = uploaded_audio.read()


# ───────────────── PROCESS ON SEND ─────────────────

if send and not st.session_state.pending_action and (prompt.strip() if prompt else audio_bytes):

    with st.status("Processing…", expanded=True) as status:

        if audio_bytes:
            st.write("🎙️ Transcribing audio…")
            try:
                transcript = pipeline.transcribe(audio_bytes)
            except Exception as e:
                st.error(f"STT failed: {e}")
                st.stop()
        else:
            transcript = prompt.strip()

        st.write(f"📝 **Transcript:** {transcript}")

        st.write("🧠 Detecting intent…")
        try:
            intent_data = pipeline.detect_intent(
                transcript,
                st.session_state.chat_context,
            )
        except Exception as e:
            st.error(f"Intent detection failed: {e}")
            st.stop()

        intent = intent_data.get("intent", "general_chat")
        st.write(f"🎯 **Intent:** `{intent}`")

        st.session_state.chat_context.append({
            "role":    "user",
            "content": transcript,
        })

        FILE_OPS = {"create_file", "write_code", "create_folder", "write_letter", "compound"}
        if intent in FILE_OPS and confirm_files:
            status.update(label="⏳ Waiting for confirmation…", state="running")
            st.session_state.pending_action = {
                **intent_data,
                "transcript": transcript,
            }
            st.session_state.chat_input = ""
            st.session_state.input_counter += 1
            st.rerun()

        st.write("⚙️ Executing…")
        try:
            result = pipeline.execute_action(
                {
                    **intent_data,
                    "transcript": transcript,
                    "context": st.session_state.chat_context[-10:],
                },
                confirmed=True,
            )
        except Exception as e:
            st.error(f"Execution failed: {e}")
            st.stop()

        status.update(label="✅ Done", state="complete")

    reply        = result.get("output", result.get("message", "Done."))
    file_path    = result.get("file_path")
    file_content = result.get("file_content") or ""
    all_results  = result.get("all_results")

    if file_path and not file_content:
        _p = Path(file_path)
        if _p.exists() and _p.is_file():
            try:
                file_content = _p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass

    st.session_state.chat_context.append({
        "role":         "assistant",
        "content":      reply,
        "intent":       intent,
        "file_path":    file_path,
        "file_content": file_content,
        "all_results":  all_results,
    })

    st.session_state.history.append({
        "time":   datetime.now().strftime("%H:%M"),
        "intent": intent,
        "text":   transcript,
    })

    st.session_state.chat_input = ""
    st.session_state.input_counter += 1
    st.session_state.audio_counter += 1
    st.rerun()