"""Folder organizer agent: LLM + 2 tools (read_text, move_file) + a loop.

Usage:
    pip install openai
    brew install ollama poppler && brew services start ollama && ollama pull qwen2.5:7b
    python organizer.py ~/Downloads            # dry run, only prints the plan
    python organizer.py ~/Downloads --apply    # actually moves files
"""
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from openai import OpenAI

MODEL = os.environ.get("ORGANIZER_MODEL", "qwen2.5:7b")
FOLDERS = {"finance", "career", "property", "identity", "insurance", "documents",
           "images", "archives", "installers", "code", "other"}
BATCH = 8
SNIPPET = 300  # chars of document text shown to the model; small model, 4096-token context
# Letter IDs, not numbers: filenames like "595917_x.pdf" made the model confuse list numbers with name digits.
IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:BATCH]
LOG = Path(__file__).with_name("moves.log")  # one line per move, so you can undo

TOOLS = [
    {"type": "function", "function": {
        "name": "read_text",
        "description": "Read the start of a document (pdf/doc/docx/txt) to learn what it is about.",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string", "enum": list(IDS), "description": "Letter ID from the list"}},
            "required": ["id"],
        },
    }},
    {"type": "function", "function": {
        "name": "move_file",
        "description": "Move a file, identified by its letter ID, into a category folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "enum": list(IDS), "description": "Letter ID from the list"},
                "subfolder": {"type": "string", "enum": sorted(FOLDERS), "description": "Category folder"},
            },
            "required": ["id", "subfolder"],
        },
    }},
]


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        cmd = ["pdftotext", "-l", "2", "-q", str(path), "-"]  # poppler, first 2 pages
    elif ext in {".doc", ".docx", ".rtf", ".odt", ".html", ".htm"}:
        cmd = ["textutil", "-convert", "txt", "-stdout", str(path)]  # built into macOS
    elif ext in {".txt", ".md", ".csv"}:
        cmd = None
    else:
        return ""
    try:
        raw = path.read_bytes()[:8000] if cmd is None else subprocess.run(cmd, capture_output=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return " ".join(raw.decode("utf-8", "ignore").split())[:SNIPPET]


def run_tool(root: Path, apply: bool, batch: list[str], done: set, peeks: dict, name: str, args: dict) -> str:
    if name == "list_files":
        lines = []
        for i, n in enumerate(batch):
            if i not in done:
                lines.append(f"{IDS[i]}: {n}")
                if i in peeks:
                    lines.append(f"   text: {peeks[i] or '(no readable text, decide from the name)'}")
        return "\n".join(lines) or "(all sorted)"
    fid = args.get("id")
    n = IDS.find(fid) if isinstance(fid, str) and len(fid) == 1 else -1
    if not 0 <= n < len(batch):
        return f"error: invalid arguments {args}"
    if name == "read_text":
        if n not in peeks:
            peeks[n] = extract_text(root / batch[n])
        return f"read {len(peeks[n])} chars of {batch[n]}"  # never log the content itself
    if name == "move_file":
        sub = args.get("subfolder")
        # Trust boundary: the model picks a letter and a fixed folder; it never supplies a path.
        if sub not in FOLDERS:
            return f"error: invalid arguments {args}"
        if n in done:
            return f"error: file {fid} was already sorted"
        src, dst_dir = root / batch[n], root / sub
        if (dst_dir / src.name).exists():
            done.add(n)
            return f"error: {sub}/{src.name} already exists, skipped"
        if apply:
            dst_dir.mkdir(exist_ok=True)
            shutil.move(src, dst_dir / src.name)
            with LOG.open("a") as f:
                f.write(f"{datetime.now():%F %T}\t{dst_dir / src.name}\t{src}\n")
        done.add(n)
        return f"{'moved' if apply else '[dry run] would move'} {src.name} -> {sub}/"
    return f"error: unknown tool {name}"


PROMPT = """Sort each file below into exactly one folder:
- finance: bank statements, payslips, invoices, tax, gift letters
- career: CVs, cover letters, job descriptions, interview prep, certificates, work training
- property: house purchase, mortgage, land registry, solicitor/conveyancing, EPC
- identity: passport, driving licence, visa, ID cards
- insurance: insurance policies, schedules, renewals
- documents: any other document
- images: jpg/png/heic/gif; archives: zip/rar/7z; installers: dmg/pkg/exe; code: source code
- other: keys, certificates (.pem/.key/.p12), anything else
For a document (pdf/doc/docx/txt) whose topic is unclear from its name and has no text shown yet,
call read_text; you will see its text next turn. Otherwise call move_file. Handle every file ID.

"""


def sort_batch(client, root: Path, apply: bool, batch: list[str]) -> None:
    done: set = set()
    peeks: dict = {}  # file index -> text snippet the model asked to read
    # The agent loop. State lives in `done`/`peeks`, not in the chat history: every turn the model gets a
    # fresh prompt listing only what's still unsorted (plus any text it read), so a small model can't lose track.
    for _ in range(5):  # step cap so a confused model can't loop forever
        left = run_tool(root, apply, batch, done, peeks, "list_files", {})
        messages = [{"role": "user", "content": PROMPT + left}]
        try:
            # max_tokens: small models sometimes ramble forever; a batch of tool calls fits easily in 1024.
            msg = client.chat.completions.create(model=MODEL, tools=TOOLS, messages=messages,
                                                 max_tokens=1024, temperature=0).choices[0].message
        except Exception as e:
            print(f"  model error: {e}")
            break
        for call in msg.tool_calls or []:
            args = json.loads(call.function.arguments or "{}")
            out = run_tool(root, apply, batch, done, peeks, call.function.name, args)
            print(f"  {call.function.name}({args}) -> {out}")
        if len(done) == len(batch):
            return
    print(f"  (left unsorted: {[n for i, n in enumerate(batch) if i not in done]})")


def main():
    root = Path(sys.argv[1]).expanduser().resolve()
    apply = "--apply" in sys.argv
    # Ollama exposes an OpenAI-compatible API locally; the key is ignored but required by the SDK.
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=120, max_retries=0)
    files = sorted(p.name for p in root.iterdir() if p.is_file() and not p.name.startswith("."))
    print(f"{datetime.now():%F %T} {'APPLY' if apply else 'DRY RUN'}: {len(files)} files in {root}", flush=True)
    # note: batches keep each conversation inside Ollama's default 4096-token context.
    for i in range(0, len(files), BATCH):
        print(f"batch {i // BATCH + 1}/{-(-len(files) // BATCH)}", flush=True)
        sort_batch(client, root, apply, files[i:i + BATCH])


if __name__ == "__main__":
    main()
