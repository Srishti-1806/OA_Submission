from __future__ import annotations

import io
import os
import re
import zipfile
import dotenv
from pathlib import Path
from fpdf import FPDF
env_path = Path(__file__).parent / ".env"
dotenv.load_dotenv(env_path)

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

class VoiceAgentPipeline:

    def __init__(self):
        
        self.stt_provider = os.getenv("STT_PROVIDER", "groq")
        self.llm_provider = os.getenv("LLM_PROVIDER", "groq")

    # =========================================================
    # STT  —  Groq Whisper
    # =========================================================

    def transcribe(self, audio_bytes: bytes) -> str:
        from groq import Groq

        client = Groq(api_key=os.environ["GROQ_API_KEY"])

        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = "audio.wav"

        text = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3",
            response_format="text",
        )

        return text.strip()

    # =========================================================
    # STREAM CHAT  —  generic LLM call, yields tokens
    # =========================================================

    def stream_chat(self, prompt: str, system: str = "You are a helpful AI agent."):
        from groq import Groq

        client = Groq(api_key=os.environ["GROQ_API_KEY"])

        try:
            resp = client.chat.completions.create(
                model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=1024,
            )

            text = resp.choices[0].message.content

            if not text:
                yield "No response generated."
            else:
                yield text

        except Exception as e:
            yield f"Error: {str(e)}"

    # =========================================================
    # STREAM CODE  —  yields clean code tokens
    # =========================================================

    def stream_code(self, description: str, language: str):
        from groq import Groq

        client = Groq(api_key=os.environ["GROQ_API_KEY"])

        # FIX: description was unused in old prompt
        prompt = (
            f"Write clean, well-commented {language} code that does the following:\n\n"
            f"{description}\n\n"
            "Rules:\n"
            "- Proper indentation (4 spaces for Python, 2 for JS/TS)\n"
            "- No markdown fences (no ``` anywhere)\n"
            "- No prose explanation before or after the code\n"
            "- Return ONLY the code"
        )

        stream = client.chat.completions.create(
            model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            stream=True,
            max_tokens=2048,
        )

        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                # Strip accidental markdown fences
                token = re.sub(r"```\w*", "", token)
                yield token

    # =========================================================
    # DETECT INTENT  —  LLM-based, not keyword hacks
    # =========================================================

    def detect_intent(self, text: str, context: list | None = None) -> dict:
        """
        Uses the LLM to classify intent as JSON.
        Falls back to keyword matching if the API call fails.
        """
        from groq import Groq
        import json

        client = Groq(api_key=os.environ["GROQ_API_KEY"])

        system = """You are an intent classifier for a voice AI agent.

Return ONLY a valid JSON object — no markdown, no explanation.

Schema:
{
  "intent": "create_file" | "write_code" | "write_letter" | "summarize" | "general_chat" | "compound" | "create_folder",
  "filename": "<suggested filename with extension, or null>",
  "language": "python" | "javascript" | "typescript" | "java" | "cpp" | "c" | "html" | "css" | "bash" | "text" | null,
  "sub_intents": ["intent1", "intent2"] | null,
  "reasoning": "<one short sentence>"
}

Intent rules:
- create_file  : user wants a new file or folder created (can be empty)
- write_code   : user wants code generated and saved to a file
- summarize    : user wants text summarised (may also ask to save it)
- general_chat : open-ended question or conversation — no file operation
- compound     : TWO or more clearly distinct actions in one utterance
                 (e.g. "write a retry function AND explain what backoff means")
"""

        try:
            resp = client.chat.completions.create(
                model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": text},
                ],
                temperature=0,
                max_tokens=256,
            )

            raw = resp.choices[0].message.content.strip()

            # Strip accidental fences
            raw = re.sub(r"```\w*\n?", "", raw).strip()

            return json.loads(raw)

        except Exception:
            # Graceful fallback — keyword matching
            return self._keyword_intent(text)

    def _keyword_intent(self, text: str) -> dict:
        t = text.lower()

        # -----------------------------
        # COMPOUND
        # -----------------------------
        if " and " in t:
            return {
                "intent": "compound",
                "filename": None,
                "language": None,
                "sub_intents": None
            }

        # -----------------------------
        # WRITE CODE (highest priority)
        # -----------------------------
        if any(x in t for x in [
            "write code",
            "generate code",
            "code for",
            "linked list",
            "stack",
            "queue",
            "tree",
            "algorithm",
            "implement",
            "function",
            "cpp",
            "c++",
            "javascript",
            "js",
            "java",
            "c#",
            "emu32"
        ]):

            # default language
            language = "python"

            if "cpp" in t or "c++" in t:
                language = "cpp"
            elif "java" in t:
                language = "java"
            elif "javascript" in t or " js " in t:
                language = "javascript"
            elif "c#" in t:
                language = "csharp"
            elif "c " in t or " c program" in t:
                language = "c"
            elif "typescript" in t or "ts" in t:
                language = "typescript"
            elif "html" in t:
                language = "html"
            elif "css" in t:
                language = "css"
            elif "bash" in t:
                language = "bash"

            return {
                "intent": "write_code",
                "filename": None,
                "language": language,
                "sub_intents": None
            }

        # -----------------------------
        # CREATE FILE
        # -----------------------------
        if ("create" in t or "make" in t) and "file" in t:
            return {
                "intent": "create_file",
                "filename": None,
                "language": None,
                "sub_intents": None
            }

        # -----------------------------
        # CREATE FOLDER
        # -----------------------------
        if any(x in t for x in ["folder", "project", "structure"]):
            return {
                "intent": "create_folder",
                "filename": "project",
                "language": None,
                "sub_intents": None
            }

        # -----------------------------
        # LETTER
        # -----------------------------
        if any(x in t for x in ["letter", "application", "email"]):
            return {
                "intent": "write_letter",
                "filename": "letter.txt",
                "language": "text",
                "sub_intents": None
            }

        # -----------------------------
        # SUMMARY
        # -----------------------------
        if any(x in t for x in [
            "summarize",
            "summary",
            "summarise",
            "history",
            "who is",
            "tell me about",
            "explain"
        ]):
            return {
                "intent": "summarize",
                "filename": None,
                "language": None,
                "sub_intents": None
            }

        # -----------------------------
        # DEFAULT
        # -----------------------------
        return {
            "intent": "general_chat",
            "filename": None,
            "language": None,
            "sub_intents": None
        }
    # =========================================================
    # EXECUTE  —  dispatch to correct handler
    # =========================================================

    def execute_action(self, data: dict, confirmed: bool = True) -> dict:
        intent = data.get("intent", "general_chat")
        text = data.get("transcript", "").lower()
        # if user pasted code-like text → treat as write_code
        if any(x in text for x in ["np.", "import", "=", "array(", "print("]):
            intent = "write_code"

        # if user asked both create + code
        if "create" in text and any(x in text for x in ["code", "linked", "function"]):
            intent = "write_code"

        handlers = {
            "create_file": self._create_file,
            "write_code": self._write_code,
            "write_letter": self._write_letter,
            "create_folder": self._create_folder,
            "create_project": self._create_folder,
            "summarize": self._summarize,
            "compound": self._compound,
        }

        handler = handlers.get(intent, self._chat)
        return handler(data)
    # =========================================================
    # CHAT
    # =========================================================

    def _chat(self, d: dict) -> dict:
        prompt = d["transcript"]

        full = "".join(self.stream_chat(prompt)).strip()

        if not full:
            full = "No response generated."

        return {
            "intent": "general_chat",
            "output": full,
            "file_path": None
        }

    # =========================================================
    # SUMMARIZE
    # =========================================================

    def _summarize(self, d: dict) -> dict:
        text = d["transcript"]

        save = bool(re.search(r"\bsave\b|\bfile\b|\btxt\b", text, re.IGNORECASE))

        prompt = f"""
    Summarize the following text in plain English paragraph.

    Rules:
    - no code
    - no python
    - no javascript
    - no bullets
    - no examples
    - only paragraph

    TEXT:
    {text}
    """

        summary = "".join(
            self.stream_chat(
                prompt,
                system="You are a summarizer. Never output code."
            )
        ).strip()

        # HARD FILTER — if model still returns code
        if any(x in summary.lower() for x in [
            "def ",
            "import ",
            "python",
            "javascript",
            "function(",
            "```"
        ]):
            summary = "".join(
                self.stream_chat(
                    f"Summarize in plain English paragraph only:\n{text}",
                    system="Return only human readable summary. No code."
                )
            ).strip()

        if not summary:
            summary = "No summary generated."

        # If not saving, still return content (for UI)
        if not save:
            return {
                "intent": "summarize",
                "output": summary,
                "file_path": None,
                "file_content": summary,
                "filename": None
            }

        # Save file
        filename = "summary.txt"
        path = OUTPUT_DIR / filename
        path.write_text(summary, encoding="utf-8")

        # IMPORTANT: for download button
        with open(path, "rb") as f:
            file_bytes = f.read()

        return {
            "intent": "summarize",
            "output": summary + f"\n\n✅ Saved to output/{filename}",
            "file_path": str(path),
            "file_content": summary,
            "file_bytes": file_bytes,
            "filename": filename
        }
    # =========================================================
    # CREATE FILE
    # =========================================================

    def _create_file(self, d: dict) -> dict:
        filename = self._safe_filename(d.get("filename") or "new_file.txt")
        path = OUTPUT_DIR / filename

        ext = path.suffix.lower()

        stubs = {
            ".py": '"""\nCreated by VoiceAgent\n"""\n\n',
            ".js": "// Created by VoiceAgent\n\n",
            ".html": "<!DOCTYPE html>\n<html>\n<body>\n\n</body>\n</html>\n",
            ".md": f"# {path.stem}\n\n",
        }

        content = stubs.get(ext, "")
        path.write_text(content, encoding="utf-8")

        return {
            "intent": "create_file",
            "filename": filename,
            "file_path": str(path),
            "output": f"✅ Created output/{filename}",
        }

    # =========================================================
    # CREATE FOLDER + FILES (GENERIC)
    # =========================================================

    def _create_folder(self, d: dict) -> dict:
        text = d["transcript"].lower()

        name = d.get("filename") or "project"
        name = self._safe_filename(name)

        base = OUTPUT_DIR / name
        base.mkdir(parents=True, exist_ok=True)

        created = []

        # FastAPI template
        if "fastapi" in text:
            (base / "routers").mkdir(exist_ok=True)
            (base / "models").mkdir(exist_ok=True)
            (base / "schemas").mkdir(exist_ok=True)

            files = {
                "main.py": "from fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get('/')\ndef read_root():\n    return {'msg':'hello'}\n",
                "routers/items.py": "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n@router.get('/')\ndef items():\n    return []\n",
                "models/__init__.py": "",
                "schemas/__init__.py": "",
            }

        # React template
        elif "react" in text:
            (base / "components").mkdir(exist_ok=True)

            files = {
                "App.jsx": "export default function App(){ return <h1>Hello</h1> }",
                "main.jsx": "import App from './App'\n",
                "components/Header.jsx": "export default function Header(){ return <div>Header</div> }"
            }

        # C++ template
        elif "cpp" in text or "c++" in text:
            files = {
                "main.cpp": "#include <iostream>\nusing namespace std;\n\nint main(){\n cout<<\"Hello\";\n}\n"
            }

        # generic python
        else:
            files = {
                "main.py": "def main():\n    print('hello project')\n\nif __name__=='__main__':\n    main()\n"
            }

        for path, content in files.items():
            f = base / path
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content)
            created.append(str(f))

        return {
            "intent": "create_folder",
            "file_path": str(base),
            "output": f"✅ Created folder {name} with {len(created)} files"
        }
    # =========================================================
    # WRITE CODE
    # =========================================================

    def _write_code(self, d: dict) -> dict:
        description = d["transcript"]
        language    = d.get("language") or "python"

        # Infer filename if not provided
        filename = d.get("filename")
        if not filename:
            ext_map = {
                "python":     ".py",
                "javascript": ".js",
                "typescript": ".ts",
                "java":       ".java",
                "cpp":        ".cpp",
                "c":          ".c",
                "html":       ".html",
                "css":        ".css",
                "bash":       ".sh",
                "text":       ".txt",
            }
            filename = f"generated{ext_map.get(language.lower(), '.txt')}"

        filename = self._safe_filename(filename)
        folder = d.get("folder")
        path = OUTPUT_DIR / folder / filename if folder else OUTPUT_DIR / filename

        code = "".join(self.stream_code(description, language)).strip()
        path.write_text(code, encoding="utf-8")

        return {
            "intent":       "write_code",
            "filename":     filename,
            "file_path":    str(path),
            "file_content": code,
            "output":       code,          # shown in chat as code block
        }

    # =========================================================
# WRITE LETTER
# =========================================================



    def _write_letter(self, d: dict) -> dict:
        text = d["transcript"]

        prompt = f"""
    Write a professional formal letter based on this request:

    {text}

    Rules:
    - Proper formatting
    - Sender address
    - Date
    - Subject
    - Body
    - Closing
    - No markdown
    Return only the letter
    """

        letter = "".join(self.stream_chat(prompt)).strip()

        if not letter:
            letter = "No content generated."

        # ensure proper filename
        filename = d.get("filename") or "letter.pdf"
        filename = self._safe_filename(filename)

        if not filename.lower().endswith(".pdf"):
            filename += ".pdf"

        path = OUTPUT_DIR / filename

        # CREATE PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Arial", size=12)

        for line in letter.split("\n"):
            pdf.multi_cell(0, 8, line)

        pdf.output(str(path))

        # READ FILE AFTER CREATION (SAFE)
        with open(path, "rb") as f:
            file_bytes = f.read()

        return {
            "intent": "write_letter",
            "filename": filename,
            "file_path": str(path),
            "output": letter,
            "file_bytes": file_bytes,
        }
    # =========================================================
    # COMPOUND  —  split on "and", run each sub-intent
    # =========================================================

    def _compound(self, d: dict) -> dict:
        text     = d["transcript"]
        parts    = [p.strip() for p in re.split(r"\band\b", text) if p.strip()]
        outputs  = []
        last_fp  = None

        for part in parts:
            sub_intent = self.detect_intent(part)
            res = self.execute_action({**sub_intent, "transcript": part})
            outputs.append(res.get("output", ""))
            if res.get("file_path"):
                last_fp = res["file_path"]

        return {
            "intent":    "compound",
            "output":    "\n\n---\n\n".join(outputs),
            "file_path": last_fp,
        }

    # =========================================================
    # ZIP ALL OUTPUT FILES
    # =========================================================

    def zip_output(self) -> str:
        zip_path = OUTPUT_DIR / "output.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in OUTPUT_DIR.iterdir():
                if f.name != "output.zip" and f.is_file():
                    zf.write(f, f.name)
        return str(zip_path)

    # =========================================================
    # SAFE FILENAME  —  prevent path traversal
    # =========================================================

    def _safe_filename(self, name: str, default: str = "output.txt") -> str:
        name = Path(name).name                    # strip any directory parts
        name = re.sub(r"[^\w.\-]", "_", name)    # allow only safe chars
        return name or default