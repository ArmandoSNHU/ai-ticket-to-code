#!/usr/bin/env python3
"""
Ticket-to-Code Agent — Convert issue tickets into working code deliverables.

Pipeline (sequential, each step informs the next):
  1. ParseTicket    — Extract structured requirements from free-form ticket text
  2. DesignPlan     — Architecture, file structure, libraries, acceptance criteria
  3. GenerateCode   — Write implementation files (The Weaver / qwen3:8b)
  4. WriteTests     — Unit tests covering acceptance criteria
  5. PRDescription  — Professional GitHub PR description ready to copy-paste

Output: /app/content/tickets/<id>/
  ├── ticket.json          — parsed requirements
  ├── design.md            — architecture plan
  ├── <files>.py|ts|go|…  — implementation files
  ├── test_<files>.py|…   — test files
  └── PR_DESCRIPTION.md   — GitHub PR description

Usage:
  python ticket_agent.py --title "Add rate limiting to API" --desc "..." --lang python
  python ticket_agent.py --file ticket.txt --lang go
  python ticket_agent.py --demo

Bridge API:
  POST /ticket/new    {"title":"...","description":"...","lang":"python","context":"..."}
  GET  /ticket/status/<id>
  GET  /ticket/list
  GET  /ticket/output/<id>/<filename>
"""

import argparse
import datetime
import json
import os
import re
import sys
import threading
import time
import uuid
import urllib.request
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────────────

OLLAMA_HOST  = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OUTPUT_DIR   = Path(os.environ.get("TICKET_OUTPUT_DIR", "/app/content/tickets"))

MODELS = {
    "parser":      os.environ.get("FAST_MODEL",      "llama3.2:1b"),
    "designer":    os.environ.get("REASONING_MODEL", "mistral:latest"),
    "coder":       os.environ.get("WEAVER_MODEL",    "qwen3:8b"),
    "tester":      os.environ.get("WEAVER_MODEL",    "qwen3:8b"),
    "pr_writer":   os.environ.get("REASONING_MODEL", "mistral:latest"),
}

# ── Session store ──────────────────────────────────────────────────────────────

_sessions: dict[str, dict] = {}
_lock = threading.Lock()

# ── LLM helper ────────────────────────────────────────────────────────────────

def _llm(model: str, system: str, user: str, max_tokens: int = 2000, timeout: int = 300) -> str:
    try:
        from ollama_sem import ollama_sem
    except ImportError:
        ollama_sem = threading.Semaphore(1)

    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": max_tokens},
    }).encode()

    with ollama_sem:
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/chat", data=payload,
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=timeout)
        return json.loads(resp.read())["message"]["content"].strip()

# ── Pipeline steps ─────────────────────────────────────────────────────────────

def parse_ticket(title: str, description: str, lang: str, context: str = "") -> dict:
    """Step 1: Extract structured requirements from raw ticket text."""
    system = """\
You are a senior software engineer extracting requirements from a ticket.
Parse the ticket and output ONLY valid JSON with this structure:
{
  "summary": "one sentence description of the feature/fix",
  "type": "feature|bugfix|refactor|performance|security",
  "lang": "programming language",
  "components": ["list of system components affected"],
  "requirements": ["list of specific technical requirements"],
  "acceptance_criteria": ["list of testable acceptance criteria"],
  "edge_cases": ["important edge cases to handle"],
  "out_of_scope": ["explicitly what NOT to implement"],
  "estimated_complexity": "low|medium|high",
  "suggested_files": ["suggested filenames to create/modify"]
}
Output ONLY the JSON object, nothing else."""

    user = f"Title: {title}\n\nDescription:\n{description}"
    if context:
        user += f"\n\nAdditional context:\n{context}"
    user += f"\n\nTarget language: {lang}"

    raw = _llm(MODELS["parser"], system, user, max_tokens=800)
    # Strip markdown fences
    raw = re.sub(r"^```[a-z]*\n?", "", raw).strip().rstrip("`").strip()
    try:
        return json.loads(raw)
    except Exception:
        return {
            "summary": title,
            "type": "feature",
            "lang": lang,
            "components": [],
            "requirements": [description],
            "acceptance_criteria": [],
            "edge_cases": [],
            "out_of_scope": [],
            "estimated_complexity": "medium",
            "suggested_files": [f"solution.{_ext(lang)}"],
        }


def design_plan(ticket: dict, lang: str) -> str:
    """Step 2: Generate architecture plan and file structure."""
    system = """\
You are a senior software architect creating an implementation plan.
Given structured requirements, produce a clear technical design document in Markdown.

Include:
## Implementation Plan

### Architecture Overview
Brief description of the approach.

### File Structure
```
filename.py — purpose
test_filename.py — tests
```

### Key Design Decisions
- Decision 1: rationale
- Decision 2: rationale

### Implementation Steps
1. Step one (what to build first)
2. Step two
3. ...

### Dependencies / Libraries
List any libraries needed and why.

### Acceptance Criteria Mapping
How each acceptance criterion will be verified.

Keep it concise and actionable. Output ONLY the Markdown."""

    user = f"Requirements:\n{json.dumps(ticket, indent=2)}\n\nTarget language: {lang}"
    return _llm(MODELS["designer"], system, user, max_tokens=1200)


def generate_code(ticket: dict, design: str, lang: str) -> dict[str, str]:
    """Step 3: Generate implementation files. Returns {filename: code}."""
    ext = _ext(lang)
    files = ticket.get("suggested_files") or [f"solution.{ext}"]

    system = f"""\
You are The Weaver, an expert {lang} developer implementing a ticket.
Write clean, production-quality {lang} code.

Requirements:
- Follow {lang} best practices and idioms
- Include proper error handling
- Add type hints/annotations where applicable
- Write clear docstrings for public functions/classes
- Handle all edge cases from the requirements
- Code must be complete and runnable, not pseudocode

Output format for EACH file:
### FILE: filename.{ext}
```{lang}
[complete file contents]
```

Generate ALL files needed. Output ONLY the file sections."""

    user = (
        f"Ticket requirements:\n{json.dumps(ticket, indent=2)}\n\n"
        f"Architecture design:\n{design}\n\n"
        f"Implement all required files."
    )

    raw = _llm(MODELS["coder"], system, user, max_tokens=3000, timeout=360)

    # Parse ### FILE: blocks
    return _parse_file_blocks(raw, lang)


def write_tests(ticket: dict, code_files: dict[str, str], lang: str) -> dict[str, str]:
    """Step 4: Generate test files for the implementation."""
    ext      = _ext(lang)
    test_fw  = _test_framework(lang)
    code_str = "\n\n".join(f"# {name}\n{code}" for name, code in code_files.items())

    system = f"""\
You are an expert {lang} developer writing comprehensive unit tests.
Use {test_fw} testing framework.

Write tests that:
- Cover every acceptance criterion
- Test happy path and edge cases
- Use descriptive test names (test_<what>_<when>_<expected>)
- Mock external dependencies appropriately
- Are runnable with a single command

Output format:
### FILE: test_solution.{ext}
```{lang}
[complete test file]
```

Output ONLY the file section."""

    user = (
        f"Acceptance criteria:\n{json.dumps(ticket.get('acceptance_criteria', []), indent=2)}\n\n"
        f"Edge cases:\n{json.dumps(ticket.get('edge_cases', []), indent=2)}\n\n"
        f"Implementation:\n{code_str[:4000]}"
    )

    raw = _llm(MODELS["tester"], system, user, max_tokens=2000, timeout=300)
    return _parse_file_blocks(raw, lang)


def write_pr_description(title: str, ticket: dict, design: str, code_files: dict, lang: str) -> str:
    """Step 5: Generate a professional GitHub PR description."""
    system = """\
You are a senior engineer writing a GitHub Pull Request description.
Write a professional, informative PR description in Markdown.

Structure:
## Summary
What this PR does and why (2-3 sentences).

## Changes
- Bullet list of specific changes made

## Implementation Notes
Key technical decisions and their rationale.

## Testing
How to test this change manually.

## Checklist
- [ ] Tests pass
- [ ] No breaking changes
- [ ] Documentation updated (if needed)
- [ ] Edge cases handled

Output ONLY the Markdown PR description."""

    file_list = ", ".join(code_files.keys())
    user = (
        f"PR Title: {title}\n\n"
        f"Ticket summary: {ticket.get('summary', '')}\n"
        f"Type: {ticket.get('type', 'feature')}\n"
        f"Files changed: {file_list}\n\n"
        f"Requirements:\n{json.dumps(ticket.get('requirements', []), indent=2)}\n\n"
        f"Acceptance criteria:\n{json.dumps(ticket.get('acceptance_criteria', []), indent=2)}"
    )
    return _llm(MODELS["pr_writer"], system, user, max_tokens=1000)

# ── Helpers ────────────────────────────────────────────────────────────────────

def _ext(lang: str) -> str:
    return {
        "python": "py", "javascript": "js", "typescript": "ts",
        "go": "go", "rust": "rs", "java": "java", "ruby": "rb",
        "cpp": "cpp", "c": "c", "kotlin": "kt", "swift": "swift",
        "php": "php", "bash": "sh", "shell": "sh",
    }.get(lang.lower(), lang.lower()[:4])


def _test_framework(lang: str) -> str:
    return {
        "python": "pytest", "javascript": "Jest", "typescript": "Jest",
        "go": "testing", "rust": "Rust built-in (#[test])",
        "java": "JUnit 5", "ruby": "RSpec", "kotlin": "JUnit 5",
    }.get(lang.lower(), "the standard testing framework")


def _parse_file_blocks(raw: str, lang: str) -> dict[str, str]:
    """Parse '### FILE: name\\n```lang\\n...```' blocks from LLM output."""
    ext     = _ext(lang)
    results = {}

    # Match ### FILE: filename blocks
    pattern = r"###\s+FILE:\s+(\S+)\s*\n```[a-z]*\n(.*?)```"
    for m in re.finditer(pattern, raw, re.DOTALL):
        fname, code = m.group(1).strip(), m.group(2).strip()
        results[fname] = code

    # Fallback: single code block
    if not results:
        m = re.search(r"```[a-z]*\n(.*?)```", raw, re.DOTALL)
        if m:
            results[f"solution.{ext}"] = m.group(1).strip()
        else:
            results[f"solution.{ext}"] = raw.strip()

    return results

# ── Full pipeline ──────────────────────────────────────────────────────────────

def run_ticket(title: str, description: str, lang: str = "python", context: str = "") -> dict:
    """
    Execute the full ticket-to-code pipeline.

    Args:
        title:       Ticket title / issue name
        description: Full ticket description
        lang:        Target programming language
        context:     Additional codebase context (optional)

    Returns:
        Session dict with all generated artifacts and their paths.
    """
    session_id = str(uuid.uuid4())[:8]
    ts = datetime.datetime.now().isoformat()

    session = {
        "id":          session_id,
        "title":       title,
        "lang":        lang,
        "status":      "running",
        "step":        "parsing",
        "started":     ts,
        "finished":    None,
        "ticket":      None,
        "design":      None,
        "code_files":  {},
        "test_files":  {},
        "pr_desc":     None,
        "output_dir":  None,
        "error":       None,
    }

    with _lock:
        _sessions[session_id] = session

    print(f"[ticket] Starting {session_id}: {title!r}", flush=True)

    try:
        # Step 1: Parse ticket
        session["step"] = "parsing"
        print(f"[ticket] {session_id} Step 1/5: Parsing ticket...", flush=True)
        ticket = parse_ticket(title, description, lang, context)
        session["ticket"] = ticket
        print(f"[ticket] {session_id} Parsed: {ticket.get('type')} / {ticket.get('estimated_complexity')} complexity", flush=True)

        # Step 2: Design plan
        session["step"] = "designing"
        print(f"[ticket] {session_id} Step 2/5: Designing architecture...", flush=True)
        design = design_plan(ticket, lang)
        session["design"] = design

        # Step 3: Generate code
        session["step"] = "coding"
        print(f"[ticket] {session_id} Step 3/5: Generating implementation...", flush=True)
        code_files = generate_code(ticket, design, lang)
        session["code_files"] = code_files
        print(f"[ticket] {session_id} Generated {len(code_files)} file(s): {list(code_files)}", flush=True)

        # Step 4: Write tests
        session["step"] = "testing"
        print(f"[ticket] {session_id} Step 4/5: Writing tests...", flush=True)
        test_files = write_tests(ticket, code_files, lang)
        session["test_files"] = test_files

        # Step 5: PR description
        session["step"] = "pr_description"
        print(f"[ticket] {session_id} Step 5/5: Writing PR description...", flush=True)
        pr_desc = write_pr_description(title, ticket, design, {**code_files, **test_files}, lang)
        session["pr_desc"] = pr_desc

        # Persist all artifacts
        slug    = re.sub(r"[^a-z0-9]+", "_", title.lower())[:40]
        out_dir = OUTPUT_DIR / f"{session_id}_{slug}"
        out_dir.mkdir(parents=True, exist_ok=True)

        (out_dir / "ticket.json").write_text(json.dumps(ticket, indent=2), encoding="utf-8")
        (out_dir / "design.md").write_text(design, encoding="utf-8")
        (out_dir / "PR_DESCRIPTION.md").write_text(pr_desc, encoding="utf-8")

        all_files = {**code_files, **test_files}
        for fname, code in all_files.items():
            safe = fname.replace("/", "_")
            (out_dir / safe).write_text(code, encoding="utf-8")

        session["output_dir"] = str(out_dir)
        session["status"]     = "done"
        session["step"]       = "done"
        session["finished"]   = datetime.datetime.now().isoformat()

        print(
            f"[ticket] {session_id} Complete — {len(all_files)} files in {out_dir}",
            flush=True,
        )

    except Exception as e:
        import traceback
        session["status"] = "error"
        session["step"]   = "error"
        session["error"]  = f"{e}\n{traceback.format_exc()[-600:]}"
        print(f"[ticket] {session_id} Error: {e}", flush=True)

    return session


def run_ticket_async(title: str, description: str, lang: str = "python", context: str = "") -> str:
    """Start ticket pipeline in background. Returns session_id immediately."""
    session_id = str(uuid.uuid4())[:8]
    session = {
        "id": session_id, "title": title, "lang": lang,
        "status": "queued", "step": "queued",
        "started": datetime.datetime.now().isoformat(),
        "finished": None, "ticket": None, "design": None,
        "code_files": {}, "test_files": {}, "pr_desc": None,
        "output_dir": None, "error": None,
    }
    with _lock:
        _sessions[session_id] = session

    def _run():
        result = run_ticket(title, description, lang, context)
        with _lock:
            _sessions[session_id].update(result)

    threading.Thread(target=_run, daemon=True, name=f"ticket-{session_id}").start()
    return session_id


def get_status(session_id: str) -> dict | None:
    with _lock:
        s = _sessions.get(session_id)
        if not s:
            return None
        # Omit large code bodies from status response
        return {k: v for k, v in s.items()
                if k not in ("design", "pr_desc") and not k.endswith("_files")}


def get_full(session_id: str) -> dict | None:
    with _lock:
        return dict(_sessions.get(session_id, {}))


def list_tickets() -> list[dict]:
    with _lock:
        return [
            {k: v for k, v in s.items()
             if k not in ("design", "pr_desc") and not k.endswith("_files")}
            for s in sorted(_sessions.values(), key=lambda x: x["started"], reverse=True)
        ]

# ── CLI ────────────────────────────────────────────────────────────────────────

DEMO_TICKET = {
    "title": "Add rate limiting middleware to REST API",
    "description": """\
We need to protect our REST API endpoints from abuse and brute-force attacks.
Implement a rate limiting middleware that:

- Limits requests per IP address (default: 100 requests per 15 minutes)
- Returns HTTP 429 Too Many Requests with Retry-After header when limit exceeded
- Uses a sliding window algorithm for accuracy
- Stores rate limit state in memory with Redis as optional backend
- Allows different limits per endpoint (configurable via decorator)
- Includes a bypass list for trusted IPs (loaded from config)
- Logs rate limit violations with IP, endpoint, and timestamp

The API is built with FastAPI (Python). We don't want to add heavy dependencies.
Performance is critical — the middleware must add <1ms overhead per request.

Acceptance criteria:
- 100 req/15min limit per IP works correctly
- 429 response includes correct Retry-After header
- Sliding window is accurate (not fixed window)
- Whitelisted IPs bypass rate limiting
- Per-endpoint limits work via @rate_limit(max_req=50, window=60) decorator
""",
}


def main():
    parser = argparse.ArgumentParser(
        description="Ticket-to-Code Agent — Convert issue tickets to working code",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --title "Add rate limiting" --desc "..." --lang python
  %(prog)s --file ticket.txt --lang go
  %(prog)s --demo
  %(prog)s --demo --output ./output/rate_limiter/
        """
    )
    parser.add_argument("--title",   help="Ticket title")
    parser.add_argument("--desc",    help="Ticket description (inline)")
    parser.add_argument("--file",    help="Text file containing ticket description")
    parser.add_argument("--lang",    default="python", help="Target language (default: python)")
    parser.add_argument("--context", default="", help="Additional codebase context")
    parser.add_argument("--demo",    action="store_true", help="Run with demo rate-limiting ticket")
    parser.add_argument("--output",  help="Output directory (default: ./ticket_output/<id>/)")
    parser.add_argument("--ollama",  default=None, help="Ollama host URL")
    parser.add_argument("--show",    choices=["code", "tests", "design", "pr", "all"],
                        default="all", help="What to print to stdout")

    args = parser.parse_args()

    if args.ollama:
        global OLLAMA_HOST
        OLLAMA_HOST = args.ollama

    if args.demo:
        title = DEMO_TICKET["title"]
        desc  = DEMO_TICKET["description"]
        lang  = args.lang
        print(f"Running demo: {title!r}\n", file=sys.stderr)
    elif args.title and (args.desc or args.file):
        title = args.title
        desc  = Path(args.file).read_text(encoding="utf-8") if args.file else args.desc
        lang  = args.lang
    else:
        parser.print_help()
        sys.exit(1)

    if args.output:
        global OUTPUT_DIR
        OUTPUT_DIR = Path(args.output)

    print(f"Pipeline starting — 5 steps (parse → design → code → test → PR)...\n", file=sys.stderr)
    t0      = time.time()
    session = run_ticket(title, desc, lang, args.context)
    elapsed = time.time() - t0

    if session.get("error"):
        print(f"Error: {session['error']}", file=sys.stderr)
        sys.exit(1)

    files = {**session.get("code_files", {}), **session.get("test_files", {})}
    print(
        f"\nDone in {elapsed:.1f}s — {len(files)} files generated → {session.get('output_dir', '.')}",
        file=sys.stderr,
    )

    # Print requested sections to stdout
    show = args.show
    if show in ("design", "all") and session.get("design"):
        print("\n" + "=" * 60)
        print("DESIGN PLAN")
        print("=" * 60)
        print(session["design"])

    if show in ("code", "all") and session.get("code_files"):
        print("\n" + "=" * 60)
        print("IMPLEMENTATION")
        print("=" * 60)
        for fname, code in session["code_files"].items():
            print(f"\n### {fname}\n```{lang}\n{code}\n```")

    if show in ("tests", "all") and session.get("test_files"):
        print("\n" + "=" * 60)
        print("TESTS")
        print("=" * 60)
        for fname, code in session["test_files"].items():
            print(f"\n### {fname}\n```{lang}\n{code}\n```")

    if show in ("pr", "all") and session.get("pr_desc"):
        print("\n" + "=" * 60)
        print("PR DESCRIPTION")
        print("=" * 60)
        print(session["pr_desc"])


if __name__ == "__main__":
    main()
