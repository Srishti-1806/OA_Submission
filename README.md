# 🎙️ VoiceAgent — Voice-Controlled Local AI Agent

A full-stack voice-controlled AI agent that accepts audio input, classifies user intent, executes local tools, and displays every step in a polished Streamlit UI.

---

## 🗂️ Project Structure

```
voice-agent/
├── app.py              # Streamlit UI (main entry point)
├── pipeline.py         # Core pipeline: STT → Intent → Action
├── output/             # 🔒 Sandbox — all generated files go here
├── requirements.txt
├── .env.example        # Copy to .env and fill in your keys
└── README.md
```

---

## 🏗️ Architecture

```
Audio Input (mic / file / text)
        │
        ▼
[1] Speech-to-Text (STT)
    ├── Groq Whisper API  (default, fast, cloud)
    ├── OpenAI Whisper API
    └── Local HuggingFace Whisper (openai/whisper-base)
        │
        ▼
[2] Intent Detection (LLM)
    ├── Ollama  (local, privacy-first) ← recommended
    ├── Groq    (fast cloud LLM)
    └── OpenAI  (GPT-4o-mini)
    │
    Detects: create_file | write_code | summarize | general_chat | compound
        │
        ▼
[3] Tool Execution
    ├── create_file  → writes a file to output/
    ├── write_code   → LLM generates code → saved to output/
    ├── summarize    → LLM summarizes, optionally saves to output/
    ├── general_chat → conversational response with session memory
    └── compound     → splits into sub-tasks and runs each
        │
        ▼
[4] Streamlit UI
    ├── Shows transcript, intent badge, action taken, output
    ├── Human-in-the-loop confirmation for file ops
    └── Session history in sidebar
```

---

## ⚙️ Setup

### 1. Clone the repo

```bash
git clone https://github.com/Srishti1806/OA_Submission.git
cd OA_Submission
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate.bat       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your API keys and preferred providers
```

### 5. (Optional) Set up Ollama for local LLM

```bash
# Install Ollama from https://ollama.com
ollama pull llama3.2
ollama serve
```

### 6. Run the app

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.


**Alternatively: set api key in .env and run the command "./run.bat"
---

## 🔧 Provider Configuration

### STT Options

| Provider | Model | Notes |
|---|---|---|
| `groq` | whisper-large-v3 | **Default** — fast, free tier available |
| `openai` | whisper-1 | Reliable, costs per minute |
| `local_whisper` | openai/whisper-base | Runs locally, needs transformers + torch |

### LLM Options

| Provider | Model | Notes |
|---|---|---|
| `ollama` | llama3.2 (default) | **Recommended** — fully local, private |
| `groq` | llama-3.3-70b-versatile | Very fast cloud inference |
| `openai` | gpt-4o-mini | High quality, small cost |

---

## 🧠 Hardware Note on STT

The default STT is **Groq Whisper API** (cloud-based) rather than running Whisper locally. This decision was made because:

- `openai/whisper-base` requires ~1GB RAM and a capable CPU/GPU for real-time transcription.
- On typical consumer machines without a discrete GPU, local Whisper adds 5–15 seconds of latency per clip.
- Groq's Whisper endpoint processes audio in under 1 second and is free up to generous rate limits.

**To use local Whisper anyway**, set `STT_PROVIDER=local_whisper` in `.env` and uncomment the transformers/torch lines in `requirements.txt`, then run `pip install -r requirements.txt`.

---

## 🎯 Supported Intents

| Intent | Example Commands |
|---|---|
| `create_file` | *"Create a text file named notes.txt"* |
| `write_code` | *"Write a Python retry decorator and save it"* |
| `summarize` | *"Summarize: The Agile manifesto values..."* |
| `general_chat` | *"What is the difference between TCP and UDP?"* |
| `compound` | *"Summarize this paragraph and save it to summary.txt"* |

---

## ✨ Features

- **Three input modes**: browser microphone, audio file upload (.wav/.mp3/etc.), or typed text
- **Pluggable backends**: swap STT and LLM providers via `.env`, no code changes
- **Human-in-the-loop**: optional confirmation prompt before any file is written
- **Compound commands**: one instruction triggers multiple sequential actions
- **Session memory**: chat history maintained for `general_chat` context
- **Graceful degradation**: errors shown in UI without crashing
- **Sandboxed output**: all file operations confined to `output/` directory

---

## 🛡️ Safety

All file creation and code writing is **strictly confined to the `output/` folder** via `_safe_filename()` which strips directory traversal sequences and rewrites paths. The agent cannot write anywhere else on your machine.

---

## 📦 Dependencies

- `streamlit` — UI framework
- `groq` — Groq API client (STT + LLM)
- `openai` — OpenAI API client (STT + LLM)
- `requests` — Ollama HTTP calls
- `python-dotenv` — `.env` loading
- `transformers`, `torch` *(optional)* — local Whisper

---

## 🔗 Links

- **Demo Video**: https://www.youtube.com/watch?v=CogucxcxqlI
- **Article**: https://dev.to/srishti1806/i-built-a-voice-controlled-local-ai-agent-that-actually-works-heres-everything-i-learned-3lal
- **Submission Form**: https://forms.gle/5x32P7zr4NvyRgK6A
