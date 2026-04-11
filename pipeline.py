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

    def stream_chat(self, prompt: str, context: list | None = None, system: str = "You are a helpful AI agent."):
        from groq import Groq

        client = Groq(api_key=os.environ["GROQ_API_KEY"])

        try:
            messages = [{"role": "system", "content": system}]

            if context:
                # Keep last 10 messages = 5 full turns (user + assistant pairs)
                for msg in context[-10:]:
                    messages.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })

            messages.append({"role": "user", "content": prompt})

            resp = client.chat.completions.create(
                model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
                messages=messages,
                temperature=0.3,
                max_tokens=1024,
            )

            text = resp.choices[0].message.content or ""

            usage = getattr(resp, "usage", None)

            tokens = {
                "prompt": usage.prompt_tokens if usage else 0,
                "completion": usage.completion_tokens if usage else 0,
                "total": usage.total_tokens if usage else 0,
            }

            yield {
                "text": text if text else "No response generated.",
                "tokens": tokens
            }

        except Exception as e:
            yield {
                "text": f"Error: {str(e)}",
                "tokens": {"prompt": 0, "completion": 0, "total": 0}
            }

    # =========================================================
    # STREAM CODE  —  yields clean code tokens
    # =========================================================

    def stream_code(self, description: str, language: str):
        from groq import Groq

        client = Groq(api_key=os.environ["GROQ_API_KEY"])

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
                token = re.sub(r"```\w*", "", token)
                yield token

    # =========================================================
    # DETECT INTENT  —  LLM-based, not keyword hacks
    # =========================================================

    def detect_intent(self, text: str, context: list | None = None) -> dict:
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
  "tasks": [
    {"intent": "...", "transcript": "...", "filename": "...", "language": "..."},
    ...
  ] | null,
  "reasoning": "<one short sentence>"
}

Intent rules:
- create_file  : user wants a new file or folder created (can be empty)
- write_code   : user wants code generated and saved to a file
- write_letter : user wants a formal letter or email written
- summarize    : user wants text summarised (may also ask to save it).
                 IMPORTANT: if the conversation history shows the assistant just
                 gave a long answer, and the user now says something short like
                 "summarize", "summarize it", "summarize karo", "summarize this",
                 "tldr", "short mein batao" — classify as summarize. The handler
                 will pull the content from context automatically.
- general_chat : open-ended question or conversation — no file operation.
                 THIS INCLUDES: recipes, cooking instructions, food queries,
                 general knowledge questions, how-to questions, definitions,
                 explanations of concepts. Do NOT classify these as write_code.
- compound     : TWO or more clearly distinct actions in one request, even if
                 not joined by "and". Examples:
                 "make a python file to add two numbers, and write a sick leave letter to principal"
                 "create a calculator in js, also summarize what recursion is"
                 "write a c++ sorting program and make a leave application"
  For compound intent, you MUST populate the "tasks" array. Each task must have:
    - intent: the sub-intent for that task
    - transcript: the portion of text describing ONLY that task (self-contained, enough for the handler to act on)
    - filename: suggested filename with extension (or null)
    - language: programming language (or null)

- Use compound whenever two or more separate deliverables are requested.
- The "tasks" array must have one entry per distinct deliverable.

IMPORTANT EXAMPLES of general_chat (NOT write_code):
- "matar paneer ki recipe batao" -> general_chat
- "biryani kaise banate hain" -> general_chat
- "what is photosynthesis" -> general_chat
- "tell me about black holes" -> general_chat

SAVE FOLLOW-UP RULE (very important):
If the conversation history shows the assistant just gave any response (recipe, explanation,
general answer, etc.), and the user now says something short like:
"txt mein save kar", "save kar", "save it", "file mein save karo", "txt file mein de do",
"save as txt", "save this", "isko save karo", "file bana do", "txt mein de"
— classify as create_file with filename like "output.txt" or topic-based name.
The handler will pull the content from context automatically.
Do NOT classify these as general_chat.
"""

        # Build messages with last 5 turns of context so classifier understands follow-ups
        classifier_messages = [{"role": "system", "content": system}]
        if context:
            for msg in context[-10:]:
                classifier_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
        classifier_messages.append({"role": "user", "content": text})

        try:
            resp = client.chat.completions.create(
                model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
                messages=classifier_messages,
                temperature=0,
                max_tokens=512,
            )

            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"```\w*\n?", "", raw).strip()
            return json.loads(raw)

        except Exception:
            return self._keyword_intent(text)

    def _keyword_intent(self, text: str) -> dict:
        t = text.lower()

        # -----------------------------
        # FOOD / RECIPE — must check BEFORE code keywords
        # so "recipe" or "kaise banate" never triggers write_code
        # -----------------------------
        food_keywords = [
            "recipe", "banao", "banate", "khana", "food", "cook",
            "dish", "ingredient", "tadka", "masala", "curry",
            "sabzi", "dal", "roti", "rice", "biryani", "paneer",
            "matar", "aloo", "chicken", "mutton", "dessert", "sweet",
            "chai", "coffee", "juice", "sauce", "soup",
        ]
        if any(x in t for x in food_keywords):
            return {
                "intent": "general_chat",
                "filename": None,
                "language": None,
                "sub_intents": None
            }

        # -----------------------------
        # COMPOUND — "and" OR multiple distinct action keywords in one request
        # -----------------------------
        action_keywords = ["write", "make", "create", "generate", "summarize", "explain", "code", "letter", "file"]
        action_hits = sum(1 for kw in action_keywords if kw in t)
        has_comma_compound = "," in t and action_hits >= 2

        if " and " in t or has_comma_compound:
            return {
                "intent": "compound",
                "filename": None,
                "language": None,
                "sub_intents": None,
                "tasks": None,
            }

        # -----------------------------
        # WRITE CODE (highest priority among tech intents)
        # Only trigger on explicit programming keywords
        # -----------------------------
        if any(x in t for x in [
            "write code",
            "generate code",
            "code for",
            "linked list",
            "stack overflow",  # tightened: "stack" alone too broad
            "data structure",
            "algorithm",
            "implement",
            " function ",      # space-padded to avoid "function" in general English
            "program to",      # "program to do X" vs generic "program"
            "write a program",
            "python script",
            "cpp program",
            "c++ program",
            "javascript code",
            "js code",
            "java code",
            "emu32",
        ]):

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
            "short mein",
            "tldr",
        ]):
            return {
                "intent": "summarize",
                "filename": None,
                "language": None,
                "sub_intents": None
            }

        # -----------------------------
        # SAVE FOLLOW-UP — "txt mein save kar", "save kar", "file mein de" etc.
        # Yeh general_chat se pehle check karna zaroori hai
        # -----------------------------
        save_keywords = [
            "save kar", "save it", "save this", "save karo",
            "txt mein", "txt file", "text file", "file mein save",
            "file bana", "file de do", "mein de do", "mein save",
            "as txt", ".txt", "isko save", "save as",
        ]
        if any(x in t for x in save_keywords):
            return {
                "intent": "create_file",
                "filename": "output.txt",
                "language": "text",
                "sub_intents": None
            }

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
        text   = data.get("transcript", "").lower()

        data.setdefault("context", [])

        # ── BUG FIX: Removed the aggressive intent override that was turning
        # general_chat (recipes, etc.) into write_code.
        #
        # The old logic used broad keywords like "sort", "print(", "import"
        # which appear in everyday Hindi/English sentences and recipes.
        #
        # New logic: only override create_file → write_code when transcript
        # contains VERY explicit programming patterns (parentheses + dot notation,
        # or explicit "program to / write code" phrases). General chat like recipes
        # is NEVER reclassified here.
        # -----------------------------------------------------------------
        explicit_code_signals = [
            "write code",
            "generate code",
            "program to ",
            "write a program",
            "def ",          # actual Python syntax in input
            "int main(",     # C/C++ syntax
            "public static", # Java
        ]
        if intent == "create_file":
            if any(x in text for x in explicit_code_signals):
                intent = "write_code"
        # NOTE: general_chat is NEVER overridden here.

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
        prompt   = d["transcript"]
        context  = d.get("context", [])
        t        = prompt.lower()

        # ── SAVE FOLLOW-UP FIX ──────────────────────────────────────────────
        # Agar user ne short message mein "save/txt" bola aur context mein
        # pichla assistant response hai, toh woh content file mein save karo.
        # Yeh tab hota hai jab detect_intent ne "general_chat" diya lekin
        # user clearly pichla jawab save karna chahta tha.
        # ────────────────────────────────────────────────────────────────────
        save_triggers = [
            "save kar", "save it", "save this", "save karo",
            "txt mein", "txt file", "text file", "file mein save",
            "file bana", "file de do", "mein de do", "mein save",
            "as txt", ".txt", "isko save", "save as",
        ]
        is_short = len(prompt.split()) <= 8
        wants_save = any(x in t for x in save_triggers)

        if is_short and wants_save and context:
            # Pichla assistant message dhundo
            prev_content = None
            for msg in reversed(context):
                if msg.get("role") == "assistant":
                    candidate = msg.get("content", "").strip()
                    # Token stats line hata do
                    candidate = re.sub(r"\n+🔢 Tokens:.*", "", candidate).strip()
                    if len(candidate.split()) > 10:
                        prev_content = candidate
                        break

            if prev_content:
                filename = "output.txt"
                path = OUTPUT_DIR / filename
                path.write_text(prev_content, encoding="utf-8")
                return {
                    "intent":       "create_file",
                    "output":       f"✅ Saved to output/{filename}",
                    "file_path":    str(path),
                    "file_content": prev_content,
                    "filename":     filename,
                    "tokens":       {"prompt": 0, "completion": 0, "total": 0},
                }

        result = list(self.stream_chat(prompt, context))[0]

        full = result["text"]
        tokens = result["tokens"]

        if not full:
            full = "No response generated."

        time = tokens['total'] * 0.0005
        stats = f"\n\n🔢 Tokens: {tokens['total']} | ⏱️ est. time: {time:.2f}s"

        return {
            "intent": "general_chat",
            "output": full + stats,
            "tokens": tokens,
            "file_path": None
        }

    # =========================================================
    # SUMMARIZE
    # =========================================================

    def _summarize(self, d: dict) -> dict:
        transcript = d["transcript"]
        context    = d.get("context", [])

        save = bool(re.search(r"\bsave\b|\bfile\b|\btxt\b", transcript, re.IGNORECASE))

        is_followup = len(transcript.split()) <= 6
        text_to_summarize = transcript

        if is_followup and context:
            for msg in reversed(context):
                if msg.get("role") == "assistant":
                    candidate = msg.get("content", "").strip()
                    candidate = re.sub(r"\n+🔢 Tokens:.*", "", candidate).strip()
                    if len(candidate.split()) > 20:
                        text_to_summarize = candidate
                        break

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
{text_to_summarize}
"""

        result = list(self.stream_chat(
            prompt,
            context=None,
            system="You are a summarizer. Never output code."
        ))[0]

        summary = result["text"]
        tokens  = result["tokens"]

        if any(x in summary.lower() for x in [
            "def ",
            "import ",
            "python",
            "javascript",
            "function(",
            "```"
        ]):
            result = list(self.stream_chat(
                prompt,
                context=None,
                system=(
                    "You are a summarizer. "
                    "Return only plain prose paragraphs. No code, no bullets, no markdown."
                )
            ))[0]
            summary = result["text"]
            tokens  = result["tokens"]

        if not summary:
            summary = "No summary generated."

        if not save:
            return {
                "intent": "summarize",
                "output": summary,
                "file_path": None,
                "file_content": summary,
                "filename": None
            }

        filename = "summary.txt"
        path = OUTPUT_DIR / filename
        path.write_text(summary, encoding="utf-8")

        return {
            "intent": "summarize",
            "output": summary + f"\n\n📊 Tokens Used: {tokens['total']}",
            "file_path": str(path),
            "file_content": summary,
            "filename": filename,
            "tokens": tokens
        }

    # =========================================================
    # CREATE FILE
    # =========================================================

    def _create_file(self, d: dict) -> dict:
        filename  = self._safe_filename(d.get("filename") or "output.txt")
        path      = OUTPUT_DIR / filename
        context   = d.get("context", [])
        transcript = d.get("transcript", "").lower()

        # ── SAVE FOLLOW-UP FIX ──────────────────────────────────────────────
        # Agar yeh follow-up save request hai (short + save keyword),
        # toh pichla assistant response file mein likhdo, empty stub nahi.
        # ────────────────────────────────────────────────────────────────────
        save_triggers = [
            "save kar", "save it", "save this", "save karo",
            "txt mein", "txt file", "text file", "file mein save",
            "file bana", "file de do", "mein de do", "mein save",
            "as txt", ".txt", "isko save", "save as",
        ]
        is_followup = len(transcript.split()) <= 8
        wants_save  = any(x in transcript for x in save_triggers)

        prev_content = None
        if is_followup and wants_save and context:
            for msg in reversed(context):
                if msg.get("role") == "assistant":
                    candidate = msg.get("content", "").strip()
                    candidate = re.sub(r"\n+🔢 Tokens:.*", "", candidate).strip()
                    if len(candidate.split()) > 10:
                        prev_content = candidate
                        break

        if prev_content:
            path.write_text(prev_content, encoding="utf-8")
            return {
                "intent":       "create_file",
                "filename":     filename,
                "file_path":    str(path),
                "file_content": prev_content,
                "output":       f"✅ Saved to output/{filename}",
            }

        # Normal empty file creation
        ext = path.suffix.lower()
        stubs = {
            ".py": '''"""\nCreated by VoiceAgent\n"""\n\n''',
            ".js": "// Created by VoiceAgent\n\n",
            ".html": "<!DOCTYPE html>\n<html>\n<body>\n\n</body>\n</html>\n",
            ".md": f"# {path.stem}\n\n",
        }
        file_content_stub = stubs.get(ext, "")
        path.write_text(file_content_stub, encoding="utf-8")

        return {
            "intent":       "create_file",
            "filename":     filename,
            "file_path":    str(path),
            "file_content": file_content_stub,
            "output":       f"✅ Created output/{filename}",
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

        elif "react" in text:
            (base / "components").mkdir(exist_ok=True)

            files = {
                "App.jsx": "export default function App(){ return <h1>Hello</h1> }",
                "main.jsx": "import App from './App'\n",
                "components/Header.jsx": "export default function Header(){ return <div>Header</div> }"
            }

        elif "cpp" in text or "c++" in text:
            files = {
                "main.cpp": "#include <iostream>\nusing namespace std;\n\nint main(){\n cout<<\"Hello\";\n}\n"
            }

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

            # BUG FIX: agar user ne transcript mein "txt file" ya "text file" bola ho
            # toh extension .txt rakho, language-based extension mat do
            transcript_lower = description.lower()
            if any(x in transcript_lower for x in ["in txt", "in a txt", "txt file", "text file", "as txt", ".txt"]):
                filename = "generated.txt"
            else:
                filename = f"generated{ext_map.get(language.lower(), '.py')}"

        filename = self._safe_filename(filename)

        folder = d.get("folder")
        if folder:
            folder = self._safe_filename(folder)
            path = OUTPUT_DIR / folder / filename
        else:
            path = OUTPUT_DIR / filename

        path.parent.mkdir(parents=True, exist_ok=True)

        code = "".join(self.stream_code(description, language)).strip()
        path.write_text(code, encoding="utf-8")

        return {
            "intent":       "write_code",
            "filename":     filename,
            "file_path":    str(path),
            "file_content": code,
            "output":       code,
        }

    # =========================================================
    # WRITE LETTER  —  BUG FIX: safe FPDF rendering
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

        result = list(self.stream_chat(
            prompt,
            context=d.get("context"),
            system="You are a professional letter writer."
        ))[0]

        letter = result.get("text", "").strip()
        tokens = result.get("tokens", {"total": 0})

        if not letter:
            letter = "No content generated."

        filename = d.get("filename") or "letter.pdf"
        filename = self._safe_filename(filename)

        # BUG FIX: agar user ne "txt" maanga ho transcript mein, toh .txt mein save karo
        # Pehle yeh hamesha .pdf force karta tha chahe user kuch bhi bole
        transcript_lower = d.get("transcript", "").lower()
        want_txt = any(x in transcript_lower for x in ["in txt", "txt file", "text file", "as txt", ".txt"])

        if want_txt:
            if not filename.lower().endswith(".txt"):
                filename = Path(filename).stem + ".txt"
            path = OUTPUT_DIR / filename
            path.write_text(letter, encoding="utf-8")
            file_bytes = path.read_bytes()
        else:
            if not filename.lower().endswith(".pdf"):
                filename += ".pdf"
            path = OUTPUT_DIR / filename
            pdf = FPDF()
            pdf.add_page()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.set_left_margin(15)
            pdf.set_right_margin(15)
            pdf.set_font("Arial", size=12)
            effective_width = pdf.w - pdf.l_margin - pdf.r_margin
            for line in letter.split("\n"):
                safe_line = line.encode("latin-1", errors="replace").decode("latin-1")
                pdf.multi_cell(effective_width, 8, safe_line)
            pdf.output(str(path))
            with open(path, "rb") as f:
                file_bytes = f.read()

        stats = f"\n\n📊 Stats:\n- 🔢 Tokens: {tokens.get('total', 0)}"

        return {
            "intent": "write_letter",
            "filename": filename,
            "file_path": str(path),
            "output": letter + stats,
            "file_content": letter,
            "file_bytes": file_bytes,
            "tokens": tokens,
        }

    # =========================================================
    # COMPOUND  —  use LLM-provided tasks list, fallback to "and" split
    # =========================================================

    def _compound(self, d: dict) -> dict:
        text    = d["transcript"]
        context = d.get("context", [])

        tasks = d.get("tasks")

        if not tasks:
            raw_parts = [p.strip() for p in re.split(r"\band\b|,(?!\s*\d)", text) if p.strip()]
            if len(raw_parts) < 2:
                raw_parts = [text]
            tasks = []
            for part in raw_parts:
                sub = self.detect_intent(part, context)
                tasks.append({
                    "intent":     sub.get("intent", "general_chat"),
                    "transcript": part,
                    "filename":   sub.get("filename"),
                    "language":   sub.get("language"),
                })

        outputs     = []
        all_results = []
        last_fp     = None

        for task in tasks:
            task_data = {
                **task,
                "transcript": task.get("transcript", text),
                "context":    context,
            }
            try:
                res = self.execute_action(task_data, confirmed=True)
            except Exception as e:
                res = {"output": f"❌ Error: {e}", "intent": task.get("intent")}

            outputs.append(res.get("output", ""))
            all_results.append(res)
            if res.get("file_path"):
                last_fp = res["file_path"]

        return {
            "intent":      "compound",
            "output":      "\n\n---\n\n".join(outputs),
            "file_path":   last_fp,
            "all_results": all_results,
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
        name = Path(name).name
        name = re.sub(r"[^\w.\-]", "_", name)
        return name or default