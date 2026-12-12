# AGENTS.md — Credgoo

**Package**: credgoo · **Parent**: [../AGENTS.md](../AGENTS.md)

## Tooling

- Python 3.9+, **uv** for package management (not pip)
- Single runtime dependency: `requests` (dev: `pytest`)

## Commands

```bash
cd packages/credgoo && uv sync                    # install deps
cd packages/credgoo && uv run pytest              # all tests — run before committing
cd packages/credgoo && uv run pytest -k "test_name"  # single test
```

## Public API

Import from the package root (`__init__.py` re-exports `get_api_key`, `setup_backend`, `CredentialStore` and the store helpers):

```python
from credgoo import get_api_key
```

🚫 **Never** use `from credgoo.credgoo import get_api_key` — that's an internal path.

`get_api_key(service)` returns `str | None` — silently `None` if credentials are missing; callers must check.

CLI: `uv run credgoo --help` (prints a key to stdout — never paste output into logs, issues or commits).

## Architecture

Two layers:

- **`credgoo/store.py`** — `CredentialStore`, the deep module. Owns the
  credential file (format + v1/v2→v3 migration), backend resolution,
  encryption-key derivation, and the local cache. Data-only interface (no
  printing); testable by injecting a backend.
- **`credgoo/credgoo.py`** — the public adapter `get_api_key()` plus the CLI
  (argparse `main()`) and thin CLI adapters that add prompts/prints and
  delegate to `CredentialStore`.

Backends live in `credgoo/backends/` (`base.py` ABC, `gdrive.py`, `airtable.py`, `cfworker.py`).
`__init__.py` re-exports the public surface, `__main__.py` is the CLI entry.

Flow: `get_api_key()` → `CredentialStore.get()` → cache check → backend
`fetch_key()` → decrypt (XOR + Base64) → cache encrypted locally.

See [CONTEXT.md](CONTEXT.md) for the domain glossary.

## Critical Rules

- 🚫 **Never** log or print plaintext API keys
- 🚫 **Never** hardcode credentials in source code
- 🚫 **Never** change file permissions away from `0o600` on cache/credential files
- ⚠️ **Ask first** before adding dependencies (this package stays minimal)

## Known Footguns

- `_decrypt_key()` (`backends/gdrive.py`) strips an 8-char IV from the front — this must match the Apps Script's `robustEncrypt()` (`appscript/code.gs`) IV logic exactly
- Cache file is `api_keys.json` (JSON), credentials file is `credgoo.txt` (also JSON despite the extension) — don't confuse them
- `--setup-backend` requires a TTY (`sys.stdin.isatty()` check) — it fails in CI/pipes

## Service Names

Not listed here — the backend is the source: `uv run credgoo --list` (names only).
Which name a provider uses: its `CREDGOO_SERVICE` constant in `uniinfer/providers/`.
