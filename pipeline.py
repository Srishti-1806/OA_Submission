from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path

import dotenv

dotenv.load_dotenv()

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

        stream = client.chat.completions.create(
            model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": prompt},
            ],
            stream=True,
            max_tokens=1024,
        )

        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token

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
  "intent":   "create_file" | "write_code" | "summarize" | "general_chat" | "compound",
  "filename": "<suggested filename with extension, or null>",
  "language": "python" | "javascript" | "typescript" | "html" | "css" | "bash" | "text" | null,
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
        """Simple keyword fallback when LLM intent call fails."""
        t = text.lower()

        if "summarize" in t or "summary" in t:
            return {"intent": "summarize",    "filename": None, "language": None, "sub_intents": None}
        if ("create" in t or "make" in t) and "file" in t:
            return {"intent": "create_file",  "filename": None, "language": None, "sub_intents": None}
        if "code" in t or "function" in t or "script" in t or "python" in t:
            return {"intent": "write_code",   "filename": None, "language": "python", "sub_intents": None}
        if " and " in t:
            return {"intent": "compound",     "filename": None, "language": None, "sub_intents": None}

        return {"intent": "general_chat", "filename": None, "language": None, "sub_intents": None}

    # =========================================================
    # EXECUTE  —  dispatch to correct handler
    # =========================================================

    def execute_action(self, data: dict, confirmed: bool = True) -> dict:
        intent = data.get("intent", "general_chat")

        handlers = {
            "create_file":  self._create_file,
            "write_code":   self._write_code,
            "summarize":    self._summarize,
            "compound":     self._compound,
        }

        handler = handlers.get(intent, self._chat)
        return handler(data)

    # =========================================================
    # CHAT
    # =========================================================

    def _chat(self, d: dict) -> dict:
        full = "".join(self.stream_chat(d["transcript"]))
        return {"intent": "general_chat", "output": full, "file_path": None}

    # =========================================================
    # SUMMARIZE
    # =========================================================

    def _summarize(self, d: dict) -> dict:
        text = d["transcript"]

        # Strip common prefixes so we summarise the actual content
        content = re.sub(
            r"^(please\s+)?(summarize|give me a summary of|can you summarize)\s*(this\s*:?)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip() or text

        prompt = f"Give a clear, concise summary with key takeaways:\n\n{content}"
        summary = "".join(self.stream_chat(prompt))

        # Optionally save if user asked to
        file_path = None
        filename = d.get("filename")
        if filename or re.search(r"\bsave\b|\bwrite to\b|\bfile\b", text, re.IGNORECASE):
            filename = self._safe_filename(filename or "summary.md")
            path = OUTPUT_DIR / filename
            path.write_text(f"# Summary\n\n{summary}\n", encoding="utf-8")
            file_path = str(path)
            summary += f"\n\n✅ Saved to `output/{filename}`"

        return {"intent": "summarize", "output": summary, "file_path": file_path}

    # =========================================================
    # CREATE FILE
    # =========================================================

    def _create_file(self, d: dict) -> dict:
        filename = self._safe_filename(d.get("filename") or "new_file.txt")
        path = OUTPUT_DIR / filename

        # Sensible stubs per extension
        ext = path.suffix.lower()
        stubs = {
            ".py":   '"""\nCreated by VoiceAgent\n"""\n\n\n',
            ".js":   "// Created by VoiceAgent\n\n",
            ".html": "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"UTF-8\">\n  <title>Document</title>\n</head>\n<body>\n\n</body>\n</html>\n",
            ".md":   f"# {path.stem}\n\n",
        }
        content = stubs.get(ext, "")
        path.write_text(content, encoding="utf-8")

        return {
            "intent":    "create_file",
            "filename":  filename,
            "file_path": str(path),
            "output":    f"✅ Created `output/{filename}`",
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
                "html":       ".html",
                "css":        ".css",
                "bash":       ".sh",
                "text":       ".txt",
            }
            filename = f"generated{ext_map.get(language.lower(), '.py')}"

        filename = self._safe_filename(filename)
        path     = OUTPUT_DIR / filename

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