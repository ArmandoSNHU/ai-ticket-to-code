# AI Ticket-to-Code Agent

> Turn a plain-English ticket into production-ready code in 5 automated steps.

Takes a feature request or bug report and produces a complete, runnable implementation: architecture plan, code files, unit tests, and a GitHub PR description — powered by local LLMs via [Ollama](https://ollama.ai).

---

## Pipeline

```
Ticket (title + description)
         │
         ▼  Step 1 — ParseTicket   (llama3.2:1b, ~5s)
         │   Extracts: requirements, acceptance criteria, edge cases
         │
         ▼  Step 2 — DesignPlan    (mistral, ~30s)
         │   Produces: architecture, file structure, library choices
         │
         ▼  Step 3 — GenerateCode  (qwen3:8b, ~60s)
         │   Writes: all implementation files, production-quality
         │
         ▼  Step 4 — WriteTests    (qwen3:8b, ~45s)
         │   Writes: unit tests covering every acceptance criterion
         │
         ▼  Step 5 — PRDescription (mistral, ~20s)
              Writes: professional GitHub PR description

Output directory:
  ticket_output/<id>/
  ├── ticket.json         ← structured requirements
  ├── design.md           ← architecture plan
  ├── solution.py         ← implementation
  ├── test_solution.py    ← unit tests
  └── PR_DESCRIPTION.md  ← ready to paste into GitHub
```

---

## Features

- **5-step sequential pipeline** — each step's output informs the next
- **Multi-model strategy** — right model for each task
- **Any programming language** — Python, JavaScript, Go, Rust, Java, and more
- **Complete deliverables** — code + tests + PR description in one run
- **Async REST API** — submit tickets, poll for results
- **100% local** — no cloud API, no data leaves your machine

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.ai) running locally

Pull the required models:

```bash
ollama pull qwen3:8b
ollama pull mistral
ollama pull llama3.2:1b
```

---

## Installation

```bash
git clone https://github.com/ArmandoSNHU/ai-ticket-to-code.git
cd ai-ticket-to-code
pip install -r requirements.txt
```

---

## Usage

### From title + description flags

```bash
python ticket_agent.py \
  --title "Add rate limiting to REST API" \
  --desc "Protect endpoints from abuse. 100 req/15min per IP. Return 429 with Retry-After header." \
  --lang python
```

### From a ticket text file

```bash
python ticket_agent.py --file my_ticket.txt --lang go
```

### Run the built-in demo

```bash
python ticket_agent.py --demo
```

### Show only specific output sections

```bash
python ticket_agent.py --demo --show code      # implementation only
python ticket_agent.py --demo --show tests     # tests only
python ticket_agent.py --demo --show pr        # PR description only
python ticket_agent.py --demo --show design    # architecture plan only
```

### Save output to a specific directory

```bash
python ticket_agent.py --demo --output ./my_output/
```

### Use a remote Ollama instance

```bash
python ticket_agent.py --demo --ollama http://192.168.1.100:11434
```

---

## Example

**Ticket input:**
> **Title:** Add sliding window rate limiter to FastAPI  
> **Description:** Protect /login from brute force. 10 attempts per minute per IP.
> Return 429 with Retry-After. Must add <1ms overhead.

**Generated files:**

`rate_limiter.py`
```python
from collections import defaultdict
from time import time
from functools import wraps
from fastapi import Request, HTTPException

class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window = window_seconds
        self._store: dict[str, list[float]] = defaultdict(list)
    ...
```

`test_rate_limiter.py`
```python
def test_rate_limit_exceeded_returns_429():
    limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60)
    for _ in range(3):
        assert limiter.is_allowed("192.168.1.1")
    assert not limiter.is_allowed("192.168.1.1")
...
```

`PR_DESCRIPTION.md`
```markdown
## Summary
Implements sliding window rate limiting middleware for FastAPI to prevent
brute-force attacks on authentication endpoints.

## Changes
- Added `SlidingWindowRateLimiter` class with O(n) cleanup on each check
- `@rate_limit(max_req, window)` decorator for per-endpoint configuration
- Returns `Retry-After` header with seconds until window resets

## Testing
`pytest test_rate_limiter.py -v` — 8 tests passing
```

---

## REST API

```bash
# Submit ticket (async)
curl -X POST http://localhost:5000/ticket/new \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Add pagination to user list",
    "description": "GET /users returns all records. Add cursor-based pagination. Max 50 per page.",
    "lang": "python"
  }'
# Returns: {"ok": true, "session_id": "b7d2e4f1", "status": "queued"}

# Poll for completion
curl http://localhost:5000/ticket/status/b7d2e4f1

# List all sessions
curl http://localhost:5000/ticket/list
```

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint |
| `WEAVER_MODEL` | `qwen3:8b` | Code + test generation model |
| `REASONING_MODEL` | `mistral:latest` | Design + PR description model |
| `FAST_MODEL` | `llama3.2:1b` | Ticket parsing model |
| `TICKET_OUTPUT_DIR` | `./ticket-output` | Output directory |

---

## Project Structure

```
ai-ticket-to-code/
├── ticket_agent.py        # Core pipeline — parse, design, code, test, PR
├── requirements.txt
├── examples/
│   ├── rate_limit_ticket.txt   # Example ticket input
│   └── rate_limit_output/      # Example generated output
└── README.md
```

---

## License

MIT — see [LICENSE](LICENSE)

---

## Author

**Armando Gomez** — [@ArmandoSNHU](https://github.com/ArmandoSNHU)
