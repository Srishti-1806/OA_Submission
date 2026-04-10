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

# ───────────────── GLASS + GRADIENT UI ─────────────────

st.markdown("""
<style>

/* main bg */
.stApp {
    background: radial-gradient(circle at 20% 20%, #0f172a, #020617);
    color: white;
}

/* sidebar glass */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15,23,42,.85), rgba(2,6,23,.95));
    backdrop-filter: blur(14px);
    border-right: 1px solid rgba(255,255,255,.06);
}

/* chat bubbles */
.chat-user {
    background: rgba(56,189,248,.15);
    padding: 12px 16px;
    border-radius: 10px;
    margin: 6px 0;
    border-left: 3px solid #38bdf8;
    font-size: 0.92rem;
    line-height: 1.6;
}

.chat-agent {
    background: rgba(16,185,129,.15);
    padding: 12px 16px;
    border-radius: 10px;
    margin: 8px 0;
    /* FIX: was "border-left:px solid" — missing value */
    border-left: 3px solid #10b981;
    font-size: 0.92rem;
    line-height: 1.6;
    white-space: pre-wrap;
}

/* code block inside agent bubble */
.chat-agent code {
    background: rgba(0,0,0,.35);
    border-radius: 6px;
    padding: 2px 6px;
    font-family: 'JetBrains Mono', 'Fira Code', monospace;
    font-size: 0.82rem;
}

/* floating input bar — pushed below main content instead of fixed
   so it doesn't overlap chat bubbles on short screens */
.floating-bar {
    position: fixed;
    bottom: 20px;
    left: 300px;
    right: 20px;
    padding: 14px;
    border-radius: 14px;
    background: rgba(15,23,42,.85);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,.08);
    z-index: 999;
}

/* spacer so last messages aren't hidden behind floating bar */
.chat-spacer {
    height: 90px;
}

/* history card */
.history-card {
    padding: 8px;
    border-radius: 10px;
    background: rgba(255,255,255,.03);
    margin-bottom: 6px;
}

/* intent badge */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-bottom: 4px;
}
.badge-create   { background: rgba(56,189,248,.2);  color: #38bdf8; }
.badge-code     { background: rgba(168,85,247,.2);  color: #a855f7; }
.badge-sum      { background: rgba(245,158,11,.2);  color: #f59e0b; }
.badge-chat     { background: rgba(16,185,129,.2);  color: #10b981; }
.badge-compound { background: rgba(232,93,138,.2);  color: #e85d8a; }

/* download button style */
.stDownloadButton > button {
    background: rgba(56,189,248,.15) !important;
    border: 1px solid rgba(56,189,248,.3) !important;
    color: #38bdf8 !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
}

/* general button */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
}

</style>
""", unsafe_allow_html=True)

# ───────────────── SESSION STATE ─────────────────





# clear after rerun


if "pipeline" not in st.session_state:
    st.session_state.pipeline = VoiceAgentPipeline()

if "chat_context" not in st.session_state:
    st.session_state.chat_context = []   # list of {role, content, intent?, file_path?}

if "history" not in st.session_state:
    st.session_state.history = []

if "chat_input" not in st.session_state:
    st.session_state.chat_input = ""
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None
if "input_counter" not in st.session_state:  # 👈 ADD THIS
    st.session_state.input_counter = 0
pipeline: VoiceAgentPipeline = st.session_state.pipeline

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

    # Output files download section
    st.markdown("### 📁 Output Files")
    output_files = sorted(OUTPUT_DIR.iterdir(), key=lambda f: f.stat().st_mtime, reverse=True) if OUTPUT_DIR.exists() else []
    if output_files:
        for f in output_files[:8]:
            if f.is_file() and f.name != "output.zip":
                with open(f, "rb") as fh:
                    st.download_button(
                        label=f"⬇ {f.name}",
                        data=fh.read(),
                        file_name=f.name,
                        key=f"side_dl_{f.name}_{f.stat().st_mtime}",
                        use_container_width=True,
                    )
        # Zip all
        if st.button("⬇ Download All (ZIP)", use_container_width=True):
            zip_path = pipeline.zip_output()
            with open(zip_path, "rb") as fh:
                st.download_button(
                    "⬇ output.zip",
                    data=fh.read(),
                    file_name="output.zip",
                    key="zip_dl",
                )
    else:
        st.caption("No files yet.")

    st.divider()
    st.markdown("### 📜 History")
    for item in reversed(st.session_state.history[-8:]):
        with st.expander(f"{item['time']} · {item['intent']}"):
            st.caption(item["text"][:120] + ("…" if len(item["text"]) > 120 else ""))

    if st.button("🗑 Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.chat_context = []
        st.session_state.chat_input = ""
        st.rerun()

# ───────────────── MAIN — CHAT DISPLAY ─────────────────

st.title("🎙️ Voice Controlled Agent")
st.markdown("### 💬 Conversation")

BADGE_MAP = {
    "create_file":  ("📄 create_file",  "badge-create"),
    "write_code":   ("💻 write_code",   "badge-code"),
    "summarize":    ("📋 summarize",    "badge-sum"),
    "general_chat": ("💬 general_chat", "badge-chat"),
    "compound":     ("⚡ compound",     "badge-compound"),
}

for msg in st.session_state.chat_context[-30:]:
    if msg["role"] == "user":
        st.markdown(
            f"<div class='chat-user'>👤 {msg['content']}</div>",
            unsafe_allow_html=True,
        )
    else:
        # Intent badge
        intent_key  = msg.get("intent", "general_chat")
        badge_label, badge_cls = BADGE_MAP.get(intent_key, ("🤖", "badge-chat"))

        # For code responses render with st.code for syntax highlighting
        content = msg["content"]
        file_content = msg.get("file_content")
        file_path    = msg.get("file_path")

        st.markdown(
            f"<span class='badge {badge_cls}'>{badge_label}</span>",
            unsafe_allow_html=True,
        )

        if file_content:
            # Show summary/prose part (non-code) in bubble, then code block
            # Split at first newline to separate any preamble
            prose = ""
            if intent_key != "write_code":
                prose = content
            if prose:
                st.markdown(
                    f"<div class='chat-agent'>🤖 {prose}</div>",
                    unsafe_allow_html=True,
                )
            lang_map = {".py": "python", ".js": "javascript", ".ts": "typescript",
                        ".html": "html", ".css": "css", ".sh": "bash",
                        ".json": "json", ".md": "markdown"}
            lang = "text"
            if file_path:
                lang = lang_map.get(Path(file_path).suffix.lower(), "text")
            st.code(file_content, language=lang, line_numbers=True)
        else:
            st.markdown(
                f"<div class='chat-agent'>🤖 {content}</div>",
                unsafe_allow_html=True,
            )

        # Inline download button for generated files
        if file_path and Path(file_path).exists():
            with open(file_path, "rb") as fh:
                st.download_button(
                    f"⬇ Download {Path(file_path).name}",
                    data=fh.read(),
                    file_name=Path(file_path).name,
                    key=f"msg_dl_{file_path}_{id(msg)}",
                )

# Spacer so floating bar doesn't cover last message
st.markdown("<div class='chat-spacer'></div>", unsafe_allow_html=True)

# ───────────────── PENDING CONFIRM (shown above input) ─────────────────

if st.session_state.pending_action:
    pa = st.session_state.pending_action
    st.warning(
        f"⚠️ Confirm **{pa['intent']}** operation"
        + (f" → `{pa.get('filename')}`" if pa.get("filename") else "")
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("✅ Confirm & Execute", use_container_width=True):
            result = pipeline.execute_action(pa, confirmed=True)
            _reply = result.get("output", result.get("message", "Done."))
            st.session_state.chat_context.append({
                "role":         "assistant",
                "content":      _reply,
                "intent":       pa["intent"],
                "file_path":    result.get("file_path"),
                "file_content": result.get("file_content"),
            })
            st.session_state.history.append({
                "time":   datetime.now().strftime("%H:%M"),
                "intent": pa["intent"],
                "text":   pa["transcript"],
            })
            st.session_state.pending_action = None
            st.session_state.chat_input = ""

            st.rerun()
    with c2:
        if st.button("❌ Cancel", use_container_width=True):

            st.session_state.chat_context.append({
                "role": "assistant",
                "content": "Operation cancelled.",
                "intent": "general_chat",
            })

            st.session_state.pending_action = None


            # IMPORTANT: clear input
            st.session_state.chat_input = ""
            st.session_state.input_counter += 1 


            st.rerun()
# ───────────────── FLOATING INPUT BAR ─────────────────

st.markdown("<div class='floating-bar'>", unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns([0.05, 0.05, 0.05, 1, 0.08])

with c1:
    with st.popover("🎤"):
        mic_audio = st.audio_input("Record voice")

with c2:
    with st.popover("📎"):
        uploaded_audio = st.file_uploader(
            "Audio file",
            type=["wav", "mp3", "m4a", "ogg", "flac"],
            key="audio_upload",
        )

# FIX: video upload removed — extracting audio from video reliably
# requires ffmpeg which may not be installed. Users can extract audio
# from video themselves and upload the audio file instead.
# Kept the column for layout balance.
with c3:
    st.markdown("<div style='padding-top:8px; color:#4a5568; font-size:0.7rem; text-align:center;'>audio<br>only</div>", unsafe_allow_html=True)

with c4:
    prompt = st.text_input(
        "chat",
        placeholder="Ask or give command...",
        label_visibility="collapsed",
        key=f"chat_input_{st.session_state.input_counter}"  # 👈 f-string key
    )

with c5:
    send = st.button("➤", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

# ───────────────── RESOLVE AUDIO INPUT ─────────────────

audio_bytes = None

# Mic takes priority over file upload
if "mic_audio" in dir() and mic_audio is not None:
    audio_bytes = mic_audio.read() if hasattr(mic_audio, "read") else bytes(mic_audio)

if audio_bytes is None and uploaded_audio is not None:
    audio_bytes = uploaded_audio.read()

# ───────────────── PROCESS ON SEND ─────────────────

if send and not st.session_state.pending_action and (prompt or audio_bytes):

    with st.status("Processing…", expanded=True) as status:

        # ── Step 1: STT ──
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

        # ── Step 2: Intent ──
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

        # Add user message now (before potential st.stop for confirm)
        st.session_state.chat_context.append({
            "role":    "user",
            "content": transcript,
        })

        # ── Step 3: Human-in-loop ──
        FILE_OPS = {"create_file", "write_code", "compound"}
        if intent in FILE_OPS and confirm_files:
            status.update(label="⏳ Waiting for confirmation…", state="running")
            st.session_state.pending_action = {
                **intent_data,
                "transcript": transcript,
            }
            # FIX: rerun instead of st.stop() so the confirm UI renders properly
            st.session_state.chat_input = ""
            st.rerun()

        # ── Step 4: Execute ──
        st.write("⚙️ Executing…")
        try:
            result = pipeline.execute_action(
                {**intent_data, "transcript": transcript},
                confirmed=True,
            )
        except Exception as e:
            st.error(f"Execution failed: {e}")
            st.stop()

        status.update(label="✅ Done", state="complete")

    # ── Add assistant reply to chat ──
    reply = result.get("output", result.get("message", "Done."))

    st.session_state.chat_context.append({
        "role":         "assistant",
        "content":      reply,
        "intent":       intent,
        "file_path":    result.get("file_path"),
        "file_content": result.get("file_content"),
    })
    st.session_state.chat_input = ""
    st.session_state.history.append({
        "time":   datetime.now().strftime("%H:%M"),
        "intent": intent,
        "text":   transcript,
    })
   

    st.session_state.input_counter += 1 
    st.rerun()
