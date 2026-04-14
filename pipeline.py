    from __future__ import annotations

    import io
    import os
    import re
    import zipfile
    import dotenv
    from pathlib import Path
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm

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
                    "prompt":     usage.prompt_tokens     if usage else 0,
                    "completion": usage.completion_tokens if usage else 0,
                    "total":      usage.total_tokens      if usage else 0,
                }

                yield {
                    "text":   text if text else "No response generated.",
                    "tokens": tokens
                }

            except Exception as e:
                yield {
                    "text":   f"Error: {str(e)}",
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
                if not chunk.choices:
                    continue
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

            classifier_messages = [{"role": "system", "content": system}]
            if context:
                for msg in context[-10:]:
                    classifier_messages.append({
                        "role":    msg["role"],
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
                parsed = json.loads(raw)
                if not isinstance(parsed, dict) or "intent" not in parsed:
                    raise ValueError("Missing intent key")
                return parsed

            except Exception:
                return self._keyword_intent(text)

        def _keyword_intent(self, text: str) -> dict:
            t = text.lower()

            # FOOD / RECIPE — check BEFORE code keywords
            food_keywords = [
                "recipe", "banao", "banate", "khana", "food", "cook",
                "dish", "ingredient", "tadka", "masala", "curry",
                "sabzi", "dal", "roti", "rice", "biryani", "paneer",
                "matar", "aloo", "chicken", "mutton", "dessert", "sweet",
                "chai", "coffee", "juice", "sauce", "soup",
            ]
            if any(x in t for x in food_keywords):
                return {"intent": "general_chat", "filename": None, "language": None, "sub_intents": None}

            # COMPOUND
            action_keywords = ["write", "make", "create", "generate", "summarize", "explain", "code", "letter", "file"]
            action_hits = sum(1 for kw in action_keywords if kw in t)
            has_comma_compound = "," in t and action_hits >= 2
            if " and " in t or has_comma_compound:
                return {"intent": "compound", "filename": None, "language": None, "sub_intents": None, "tasks": None}

            # WRITE CODE
            if any(x in t for x in [
                "write code", "generate code", "code for", "linked list",
                "stack overflow", "data structure", "algorithm", "implement",
                " function ", "program to", "write a program", "python script",
                "cpp program", "c++ program", "javascript code", "js code",
                "java code", "emu32",
            ]):
                language = "python"
                if "cpp" in t or "c++" in t:            language = "cpp"
                elif "java" in t:                        language = "java"
                elif "javascript" in t or " js " in t:  language = "javascript"
                elif "c#" in t:                          language = "csharp"
                elif "c " in t or " c program" in t:    language = "c"
                elif "typescript" in t or "ts" in t:     language = "typescript"
                elif "html" in t:                        language = "html"
                elif "css" in t:                         language = "css"
                elif "bash" in t:                        language = "bash"
                return {"intent": "write_code", "filename": None, "language": language, "sub_intents": None}

            # CREATE FILE
            if ("create" in t or "make" in t) and "file" in t:
                return {"intent": "create_file", "filename": None, "language": None, "sub_intents": None}

            # CREATE FOLDER
            if any(x in t for x in ["folder", "project", "structure", "fastapi", "zip folder", "zip mein"]):
                return {"intent": "create_folder", "filename": "project", "language": None, "sub_intents": None}

            # LETTER
            if any(x in t for x in ["letter", "application", "email"]):
                return {"intent": "write_letter", "filename": "letter.txt", "language": "text", "sub_intents": None}

            # SUMMARY
            if any(x in t for x in ["summarize", "summary", "summarise", "short mein", "tldr"]):
                return {"intent": "summarize", "filename": None, "language": None, "sub_intents": None}

            # SAVE FOLLOW-UP
            save_keywords = [
                "save kar", "save it", "save this", "save karo",
                "txt mein", "txt file", "text file", "file mein save",
                "file bana", "file de do", "mein de do", "mein save",
                "as txt", ".txt", "isko save", "save as",
            ]
            if any(x in t for x in save_keywords):
                return {"intent": "create_file", "filename": "output.txt", "language": "text", "sub_intents": None}

            return {"intent": "general_chat", "filename": None, "language": None, "sub_intents": None}

        # =========================================================
        # EXECUTE  —  dispatch to correct handler
        # =========================================================

        def execute_action(self, data: dict, confirmed: bool = True) -> dict:
            intent = data.get("intent", "general_chat")
            text   = data.get("transcript", "").lower()

            data.setdefault("context", [])

            explicit_code_signals = [
                "write code", "generate code", "program to ",
                "write a program", "def ", "int main(", "public static",
            ]
            if intent == "create_file":
                if any(x in text for x in explicit_code_signals):
                    intent = "write_code"

            handlers = {
                "create_file":    self._create_file,
                "write_code":     self._write_code,
                "write_letter":   self._write_letter,
                "create_folder":  self._create_folder,
                "create_project": self._create_folder,
                "summarize":      self._summarize,
                "compound":       self._compound,
            }

            handler = handlers.get(intent, self._chat)
            return handler(data)

        # =========================================================
        # CHAT
        # =========================================================

        def _chat(self, d: dict) -> dict:
            prompt  = d["transcript"]
            context = d.get("context", [])
            t       = prompt.lower()

            save_triggers = [
                "save kar", "save it", "save this", "save karo",
                "txt mein", "txt file", "text file", "file mein save",
                "file bana", "file de do", "mein de do", "mein save",
                "as txt", ".txt", "isko save", "save as",
            ]
            is_short   = len(prompt.split()) <= 8
            wants_save = any(x in t for x in save_triggers)

            if is_short and wants_save and context:
                prev_content = None
                for msg in reversed(context):
                    if msg.get("role") == "assistant":
                        candidate = msg.get("content", "").strip()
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

            full   = result["text"] or "No response generated."
            tokens = result["tokens"]

            elapsed = tokens['total'] * 0.0005
            stats = f"\n\n🔢 Tokens: {tokens['total']} | ⏱️ est. time: {elapsed:.2f}s"

            return {
                "intent":    "general_chat",
                "output":    full + stats,
                "tokens":    tokens,
                "file_path": None,
            }

        # =========================================================
        # SUMMARIZE
        # =========================================================

        def _summarize(self, d: dict) -> dict:
            transcript = d["transcript"]
            context    = d.get("context", [])

            save = bool(re.search(r"\bsave\b|\bfile\b|\btxt\b", transcript, re.IGNORECASE))

            is_followup       = len(transcript.split()) <= 6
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

            result  = list(self.stream_chat(prompt, context=None, system="You are a summarizer. Never output code."))[0]
            summary = result.get("text", "") or ""
            tokens  = result.get("tokens", {"prompt": 0, "completion": 0, "total": 0})

            if any(x in summary.lower() for x in ["def ", "import ", "python", "javascript", "function(", "```"]):
                result  = list(self.stream_chat(
                    prompt, context=None,
                    system="You are a summarizer. Return only plain prose paragraphs. No code, no bullets, no markdown."
                ))[0]
                summary = result["text"]
                tokens  = result["tokens"]

            if not summary:
                summary = "No summary generated."

            if not save:
                return {
                    "intent":       "summarize",
                    "output":       summary,
                    "file_path":    None,
                    "file_content": summary,
                    "filename":     None,
                }

            filename = "summary.txt"
            path = OUTPUT_DIR / filename
            path.write_text(summary, encoding="utf-8")

            return {
                "intent":       "summarize",
                "output":       summary + f"\n\n📊 Tokens Used: {tokens['total']}",
                "file_path":    str(path),
                "file_content": summary,
                "filename":     filename,
                "tokens":       tokens,
            }

        # =========================================================
        # CREATE FILE
        # =========================================================

        def _create_file(self, d: dict) -> dict:
            filename        = self._safe_filename(d.get("filename") or "output.txt")
            path            = OUTPUT_DIR / filename
            context         = d.get("context", [])
            transcript_raw  = d.get("transcript", "")
            transcript      = transcript_raw.lower()

            save_triggers = [
                "save kar", "save it", "save this", "save karo",
                "txt mein", "txt file", "text file", "file mein save",
                "file bana", "file de do", "mein de do", "mein save",
                "as txt", ".txt", "isko save", "save as",
            ]
            is_followup = len(transcript_raw.split()) <= 8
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

            ext = path.suffix.lower()
            stubs = {
                ".py":   '"""\nCreated by VoiceAgent\n"""\n\n',
                ".js":   "// Created by VoiceAgent\n\n",
                ".html": "<!DOCTYPE html>\n<html>\n<body>\n\n</body>\n</html>\n",
                ".md":   f"# {path.stem}\n\n",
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
        # CREATE FOLDER + FILES
        # =========================================================

        def _create_folder(self, d: dict) -> dict:
            import json

            transcript = d["transcript"]
            t_lower    = transcript.lower()

            name = d.get("filename") or "project"
            name = Path(self._safe_filename(name)).stem  # strip any extension from folder name

            base = OUTPUT_DIR / name
            base.mkdir(parents=True, exist_ok=True)

            wants_crud_split = any(x in t_lower for x in [
                "alag alag", "alag file", "different files", "separate files",
                "har operation", "crud alag", "split kar", "alag kar",
            ])

            if wants_crud_split:
                plan_prompt = f"""
        User wants CRUD operations split into separate files for: {transcript}

        Return ONLY a JSON array where EACH CRUD operation (Create, Read, Update, Delete)
        is its own file, plus a main.py that imports and uses all of them.

        [
        {{"filename": "create_ops.py", "description": "Functions to INSERT / CREATE records in the database"}},
        {{"filename": "read_ops.py",   "description": "Functions to SELECT / READ / fetch records from the database"}},
        {{"filename": "update_ops.py", "description": "Functions to UPDATE existing records in the database"}},
        {{"filename": "delete_ops.py", "description": "Functions to DELETE records from the database"}},
        {{"filename": "db.py",         "description": "Database connection and setup (SQLite or in-memory)"}},
        {{"filename": "main.py",       "description": "Entry point: imports all crud modules and demonstrates each operation"}}
        ]

        Return ONLY the JSON array. No explanation, no markdown, no backticks.
        """
            else:
                plan_prompt = f"""
        User wants a Python project folder for: {transcript}

        Return ONLY a JSON array of files to create. Each item:
        {{"filename": "xxx.py", "description": "what this file should contain (detailed)"}}

        Example for FastAPI CRUD + JWT + DB:
        [
        {{"filename": "database.py", "description": "SQLAlchemy engine, SessionLocal, Base setup with sqlite database connection"}},
        {{"filename": "models.py",   "description": "SQLAlchemy User model with id, username, email, hashed_password fields"}},
        {{"filename": "crud.py",     "description": "CRUD operations: create_user, get_user, get_users, update_user, delete_user using SQLAlchemy session"}},
        {{"filename": "auth.py",     "description": "JWT auth: create_access_token, verify_token using python-jose, password hashing with passlib bcrypt"}},
        {{"filename": "schemas.py",  "description": "Pydantic schemas: UserCreate, UserResponse, Token, TokenData"}},
        {{"filename": "main.py",     "description": "FastAPI app with routes for register, login (returns JWT), and protected CRUD endpoints"}}
        ]

        Return ONLY the JSON array. No explanation, no markdown, no backticks.
        """

            plan_result = list(self.stream_chat(
                plan_prompt,
                system="You are a code architect. Return only a raw JSON array, no markdown, no backticks."
            ))[0]

            raw = plan_result["text"].strip()
            raw = re.sub(r"```(?:json)?\n?", "", raw)
            raw = re.sub(r"```", "", raw)
            raw = raw.strip()

            # Pre-initialize so file_plan is ALWAYS defined, even if LLM output fails to parse
            file_plan = [
                {"filename": "create_ops.py", "description": "Python functions to INSERT records into SQLite database using sqlite3 module. Include a function create_record(conn, data) that takes a connection and dict, and inserts into a 'records' table."},
                {"filename": "read_ops.py",   "description": "Python functions to SELECT and READ records from SQLite database. Include get_all_records(conn) and get_record_by_id(conn, id) functions."},
                {"filename": "update_ops.py", "description": "Python functions to UPDATE existing records in SQLite database. Include update_record(conn, id, new_data) function."},
                {"filename": "delete_ops.py", "description": "Python functions to DELETE records from SQLite database. Include delete_record(conn, id) function."},
                {"filename": "db.py",         "description": "SQLite database connection setup. Create a 'records' table with id, name, value columns. Include get_connection() function returning sqlite3 connection."},
                {"filename": "main.py",       "description": "Entry point that imports all crud modules, creates DB connection, and demonstrates create, read, update, delete operations with sample data."},
            ]

            match = re.search(r'\[.*\]', raw, re.DOTALL)
            if match:
                raw = match.group(0)

            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list) and len(parsed) > 0:
                    file_plan = parsed  # only overwrite if we got a valid non-empty list
            except Exception:
                pass  # file_plan stays as the fallback above

            created = []
            for item in file_plan:
                fname = self._safe_filename(item.get("filename", "output.py"))
                desc  = item.get("description", transcript)

                code_prompt = (
                    f"Write complete, well-commented Python code for:\n\n{desc}\n\n"
                    "Rules:\n- No markdown fences\n- Return ONLY the code\n- 4 space indentation"
                )
                code_result = list(self.stream_chat(
                    code_prompt,
                    system="You are a Python code generator. Return ONLY raw Python code, no markdown, no explanation."
                ))[0]
                code = code_result.get("text", "# Error generating code").strip()
                code = re.sub(r"```\w*\n?|```", "", code).strip()

                fpath = base / fname
                fpath.write_text(code, encoding="utf-8")
                created.append(fname)

            zip_path = OUTPUT_DIR / f"{name}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in base.rglob("*"):
                    if f.is_file():
                        zf.write(f, Path(name) / f.relative_to(base))

            return {
                "intent":       "create_folder",
                "file_path":    str(zip_path),
                "filename":     f"{name}.zip",
                "file_content": "\n".join(created),
                "output":       (
                    f"✅ Created '{name}' folder with {len(created)} files:\n"
                    + "\n".join(f"  • {f}" for f in created)
                    + "\n📦 ZIP ready to download!"
                ),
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

            code_prompt = (
                f"Write complete, well-commented {language} code for:\n\n{description}\n\n"
                "Rules:\n- No markdown fences\n- Return ONLY the code\n- 4 space indentation"
            )
            code_result = list(self.stream_chat(
                code_prompt,
                system=f"You are a {language} code generator. Return ONLY raw code, no markdown, no explanation."
            ))[0]
            code = code_result.get("text", "# Error generating code").strip()
            code = re.sub(r"```\w*\n?|```", "", code).strip()
            path.write_text(code, encoding="utf-8")

            return {
                "intent":       "write_code",
                "filename":     filename,
                "file_path":    str(path),
                "file_content": code,
                "output":       code,
            }

        # =========================================================
        # WRITE LETTER  —  reportlab (Unicode-safe, never truncates)
        # =========================================================

        def _write_letter(self, d: dict) -> dict:
            text = d["transcript"]

            prompt = f"""
    Write a professional formal letter based on this request:

    {text}

    STRICT RULES:
    - Every single line must be LEFT aligned only
    - Do NOT use two-column layout
    - Do NOT put address on the right side
    - Do NOT put anything in the right side, keep everything left aligned
    - Do NOT use tabs or spaces to push text to the right
    - Sender name and address: top left
    - Date: below sender, left side
    - Recipient name and address: below date, left side
    - Subject, body, closing: all left aligned
    - No markdown, no brackets like [Your Name] — use placeholder text like "John Doe" instead
    - Return only the letter text, nothing else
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

            transcript_lower = d.get("transcript", "").lower()
            want_txt = any(x in transcript_lower for x in ["in txt", "txt file", "text file", "as txt", ".txt"])

            stats      = f"\n\n📊 Stats:\n- 🔢 Tokens: {tokens.get('total', 0)}"
            file_bytes = b""  # pre-initialize; overwritten below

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

                styles = getSampleStyleSheet()
                normal = styles["Normal"]
                normal.fontName    = "Helvetica"
                normal.fontSize    = 11
                normal.leading     = 16
                normal.leftIndent  = 0
                normal.rightIndent = 0

                doc = SimpleDocTemplate(
                    str(path),
                    pagesize=A4,
                    leftMargin=20 * mm,
                    rightMargin=20 * mm,
                    topMargin=20 * mm,
                    bottomMargin=20 * mm,
                )
                story = []
                for line in letter.split("\n"):
                    if line.strip() == "":
                        story.append(Spacer(1, 6))
                    else:
                        safe = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        story.append(Paragraph(safe, normal))

                doc.build(story)

                with open(path, "rb") as f:
                    file_bytes = f.read()

            return {
                "intent":       "write_letter",
                "filename":     filename,
                "file_path":    str(path),
                "output":       letter + stats,
                "file_content": letter,
                "file_bytes":   file_bytes,
                "tokens":       tokens,
            }

        # =========================================================
        # COMPOUND  —  use LLM-provided tasks list, fallback to "and" split
        # =========================================================

        def _compound(self, d: dict) -> dict:
            text    = d["transcript"]
            context = d.get("context", [])
            tasks   = d.get("tasks")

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
        # ZIP ALL OUTPUT FILES — top-level only, skips project subfolders
        # =========================================================

        def zip_output(self) -> str:
            zip_path = OUTPUT_DIR / "output.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in OUTPUT_DIR.iterdir():      # top-level only, no rglob
                    if f.is_file() and f.name != "output.zip":
                        zf.write(f, f.name)
            return str(zip_path)

        # =========================================================
        # SAFE FILENAME  —  prevent path traversal
        # =========================================================

        def _safe_filename(self, name: str, default: str = "output.txt") -> str:
            name = Path(name).name
            name = re.sub(r"[^\w.\-]", "_", name)
            return name or default
