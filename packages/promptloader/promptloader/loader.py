"""kontextprompts.loader — shared workflow-prompt resolver.

Single source of truth for loading the engine's *workflow* prompts (the
"how to think": retriever, router, extract*, prüfeKriterium, sheetreact, …).
Business content (PAs/FAPs) is NOT resolved here — that lives in the OFS data
layer (see ADR 0001).

Resolution (first matching tier wins):
  1. literal file path (any extension) — read directly
  2. ``$KONTEXT_PROMPTS_DIR/<package>/`` — explicit override tree
  3. default clone ``<discovered>/<package>/`` — the in-place kontext-prompts checkout
  4. ``./prompts/`` — CWD-local pack
  5. bundled in-package copy — the consumer's own ``prompts/`` (last resort)

Within a package tree the loader resolves by **basename** recursively (prompts
may live in functional subdirs — ADR 0002); ``README.md``, anything under a
``_*``-prefixed or ``docs/`` dir is excluded from the active set. Basenames must
be unique within a package (the index build raises on a duplicate). A loud
warning fires when the bundled tier is hit with no clone and no env-var.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import yaml
import frontmatter as _FM
from frontmatter.default_handlers import YAMLHandler

# ── Optional dotenv support (low-priority: shell > .env.local > .env) ──
# Store where .env was found so _env_path can resolve relative paths.
_DOTENV_DIR: Path | None = None
try:
    from dotenv import find_dotenv
    from dotenv import load_dotenv as _load_dotenv

    _dotenv_path = find_dotenv(usecwd=True)
    if _dotenv_path:
        _DOTENV_DIR = Path(_dotenv_path).parent
        _load_dotenv(_dotenv_path, override=False)
        _local_path = _DOTENV_DIR / ".env.local"
        if _local_path.is_file():
            _load_dotenv(str(_local_path), override=True)
    del _load_dotenv, find_dotenv, _dotenv_path
except ImportError:
    pass

AUTO_FIELDS = ("version", "content_sha256")  # excluded from the semantic fingerprint


# ── frontmatter + fingerprint (mirrors the kontext-prompts CLI) ──────────
_FM_HANDLER = YAMLHandler()  # Parsen via etablierter Lib (python-frontmatter)


def _split_frontmatter(text: str) -> tuple[str, str]:
    """(frontmatter-rohtext, body) — geparst von python-frontmatter
    (etablierte Jekyll-style-Lib, keine Hand-Parser mehr). Der Adapter
    normalisiert nur auf unseren Vertrag: kein FM / ungeschlossen →
    ("", text); beide Teile links gestript (der Handler lässt führende
    Newlines stehen und wirft ValueError ohne Delimiter).

    Detection via frontmatter.checks() (offizielle API, ANKER am
    Dateianfang) — BaseHandler.split() allein ist UNANCHORED
    (FM_BOUNDARY mit re.MULTILINE matcht `---`-HRs mitten im Dokument;
    Fund 2026-10-08: jurisin_guide.md — Abschnitt zwischen zwei HRs
    wurde YAML-Str → AttributeError in _get_version → prompts-tree
    500 am Worker)."""
    try:
        if not _FM.checks(text):
            return "", text
        front, body = _FM_HANDLER.split(text)
    except (ValueError, TypeError):
        return "", text
    return front.lstrip("\n"), body.lstrip("\n")


def _semantic_fingerprint(text: str) -> str:
    """sha256 of body + frontmatter minus the auto fields (no circularity)."""
    front, body = _split_frontmatter(text)
    meta = {}
    if front.strip():
        try:
            meta = yaml.safe_load(front) or {}
            if not isinstance(meta, dict):
                meta = {}  # scalar/list-YAML (HR-False-Positive) — kein FM
        except yaml.YAMLError:
            meta = {}
    clean = {k: v for k, v in meta.items() if k not in AUTO_FIELDS}
    canonical = yaml.safe_dump(clean, sort_keys=True, allow_unicode=True).strip()
    return hashlib.sha256((canonical + "\n\u0000\n" + body).encode("utf-8")).hexdigest()


def _get_version(text: str) -> str | None:
    front, _ = _split_frontmatter(text)
    if not front.strip():
        return None
    try:
        meta = yaml.safe_load(front) or {}
    except yaml.YAMLError:
        return None
    if not isinstance(meta, dict):
        return None  # scalar/list-YAML (HR-False-Positive) — keine Version
    v = meta.get("version")
    return str(v) if v is not None else None


# ── location discovery ───────────────────────────────────────────────────
def _env_path(var: str) -> Path | None:
    v = os.environ.get(var)
    if not v:
        return None
    p = Path(v).expanduser()
    if not p.is_absolute() and _DOTENV_DIR is not None:
        # Resolve relative paths against the directory where .env was found.
        p = _DOTENV_DIR / p
    return p


def _resolve_pkg_dir(root: Path, package: str) -> Path | None:
    """Find a package directory — checks system/ first (new structure), then root (legacy)."""
    for candidate in (root / "system" / package, root / package):
        if candidate.is_dir():
            return candidate
    return None


def _clone_dir() -> Path | None:
    """The default in-place kontext-prompts checkout (NOT the explicit env override)."""
    pur = _env_path("PYTHON_UTILS_ROOT")
    if pur:
        c = pur.parent / "kontext-prompts"
        if c.is_dir():
            return c
    c = Path.cwd() / "kontext-prompts"
    if c.is_dir():
        return c
    c = Path.home() / "code" / "kontext-prompts"
    if c.is_dir():
        return c
    c = Path.home() / "code" / "kontext.one" / "kontext-prompts"
    if c.is_dir():
        return c
    return None


def split_frontmatter(text: str) -> tuple[str, str]:
    """PUBLIC: split a prompt/markdown file into (frontmatter, body).

    Thin stable wrapper over the internal parser — consumers outside this
    package (robotni-arq's prompt routes) must not import underscore API
    (robotni-Paket-Review R7: every promptloader refactor broke them lazily
    at runtime)."""
    return _split_frontmatter(text)


def frontmatter_version(text: str) -> str | None:
    """PUBLIC: the ``version:`` field of a file's frontmatter, or None."""
    return _get_version(text)


def get_prompts_root() -> Path | None:
    """The resolved kontext-prompts root directory (clone or env override).

    Use this to access non-prompt content (e.g. ``fachbibliothek/pas/``,
    ``fachbibliothek/faps/``) that lives in the repo but isn't loaded by
    :func:`load_prompt`.
    """
    env = _env_path("KONTEXT_PROMPTS_DIR")
    if env and env.is_dir():
        return env
    return _clone_dir()


def _bundled_dir(package: str | None) -> Path | None:
    """The consumer's bundled prompts/, discovered by importing the package."""
    if not package:
        return None
    try:
        import importlib

        mod = importlib.import_module(package)
        bases = []
        if getattr(mod, "__path__", None):
            bases = [Path(p).resolve() for p in mod.__path__]
        elif getattr(mod, "__file__", None):
            bases = [Path(mod.__file__).resolve().parent]
        for base in bases:
            for cand in (base.parent / "prompts", base / "prompts"):
                if cand.is_dir():
                    return cand
    except Exception:
        pass
    return None


def _git_head_text(root: Path, rel: str) -> str | None:
    """File contents at HEAD inside `root` (a git repo), or None if absent/not a repo."""
    r = subprocess.run(
        ["git", "show", f"HEAD:{rel}"], cwd=str(root), capture_output=True, text=True
    )
    return r.stdout if r.returncode == 0 else None


def _warn_bundled(name: str, package: str | None) -> None:
    if not _clone_dir() and not _env_path("KONTEXT_PROMPTS_DIR"):
        print(
            f"kontextprompts: WARNING — '{name}' ({package or '?'}) resolved from the "
            "BUNDLED fallback: no kontext-prompts clone found and $KONTEXT_PROMPTS_DIR "
            "unset. Clone kontext-prompts alongside python-utils or set KONTEXT_PROMPTS_DIR.",
            file=sys.stderr,
        )


# ── recursive active-set index (ADR 0002) ────────────────────────────────
_INDEX_CACHE: dict[str, dict[str, Path]] = {}


def _is_excluded(path: Path, pkg_dir: Path) -> bool:
    """Skip README.md and anything under a _*-prefixed or `docs/` dir (within pkg_dir)."""
    if path.name.lower() == "readme.md":
        return True
    try:
        ancestors = path.relative_to(pkg_dir).parts[:-1]
    except ValueError:
        return False
    return any(p == "docs" or p.startswith("_") for p in ancestors)


def _index(pkg_dir: Path) -> dict[str, Path]:
    """Cached basename→path map of active prompts under pkg_dir (recursive, skip rules).

    Enforces per-package basename uniqueness — raises FileNotFoundError on a duplicate.
    """
    key = str(pkg_dir)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    idx: dict[str, Path] = {}
    for path in sorted(pkg_dir.rglob("*.md")):
        if _is_excluded(path, pkg_dir):
            continue
        base = path.stem
        if base in idx:
            raise FileNotFoundError(
                f"prompt name {base!r} is not unique under {pkg_dir}: "
                f"{idx[base]} and {path}"
            )
        idx[base] = path
    _INDEX_CACHE[key] = idx
    return idx


def _resolve_in_dir(pkg_dir: Path, stem: str) -> Path | None:
    """Resolve <stem>.md anywhere under pkg_dir (recursive, cached). None if absent/not a dir."""
    if not pkg_dir.is_dir():
        return None
    return _index(pkg_dir).get(stem)


def _active_prompts(pkg_dir: Path):
    """Yield active prompt paths under pkg_dir (recursive, skip rules), sorted."""
    if not pkg_dir.is_dir():
        return []
    return [p for p in sorted(pkg_dir.rglob("*.md")) if not _is_excluded(p, pkg_dir)]


# ── includes: {{> pfad.md}} — geteilte Regelblöcke, EINE Quelle ───────────
# ── includes: {{> pfad.md}} — geteilte Regelblöcke, EINE Quelle ───────────
# Syntax (eigene Zeile): {{> _regeln/datum-format.md}}
# Pfad relativ zum PAKET-Root (z.B. system/agentos/). Partials tragen eigenes
# Frontmatter (Version), das beim Einbetten GESTRIPPEN wird. Der kontext-
# prompts-CLI spiegelt die Semantik fürs Version-Bumping (fingerprint der
# AUFGELÖSTEN Texte) — Syntax hier ändern heißt dort ändern.
_MAX_INCLUDE_DEPTH = 5


def _include_path_of(line: str) -> str | None:
    """``  {{> pfad.md}}  `` → ``pfad.md``; jede andere Zeile → None.

    Reine String-Operationen — lesbar und ohne Escape-Suppe (Regex-Verbot
    an dieser Stelle ist bewusst: die Syntax soll mit dem Auge parsbar sein)."""
    stripped = line.strip()
    if not (stripped.startswith("{{>") and stripped.endswith("}}")):
        return None
    inner = stripped[3:-2].strip()
    return inner or None


def _is_fence(line: str) -> bool:
    """Code-Fence-Zeile (``` oder ~~~, auch eingerückt)?

    DREI Tildes — zwei (~ ~ ohne Leerzeichen) sind Markdown-Strike-Through,
    keine Fence."""
    stripped = line.lstrip()
    return stripped.startswith(("```", "~~~"))


def _split_fences(text: str) -> list[tuple[str, bool]]:
    """Zeilen als (zeile, auflösbar)-Paare — Zeilen INNERHALB von Code-Fences
    sind tabu. Zweistatus-Scanner: eine Fence-Zeile schaltet um. Expliziter
    Zustand statt Blind-Matching über den Ganzen — Prompt-Inhalte mit
    Syntax-Beispielen bleiben unangetastet."""
    out: list[tuple[str, bool]] = []
    in_fence = False
    for line in text.splitlines(keepends=True):
        if _is_fence(line):
            in_fence = not in_fence
            out.append((line, False))
            continue
        out.append((line, not in_fence))
    return out


def _gilt_fuer(kopf: str, fuer: str) -> bool:
    """Gilt ein Regelblock für die Prüfanweisung ``fuer``? Nennt sein Kopf ``nur_fuer``, nur für die dort genannten; ohne Angabe oder ohne
    ``fuer`` immer: Weglassen darf nur, wer weiß, was geprüft wird."""
    nur = (yaml.safe_load(kopf) or {}).get("nur_fuer") if fuer and "nur_fuer" in kopf else None
    return not nur or fuer in nur


def resolve_includes(text: str, base_dir: Path, _stack: tuple = (), *, fuer: str = "") -> str:
    """Löse ``{{> pfad.md}}``-Zeilen relativ zu ``base_dir`` auf (rekursiv).

    Fail loud: fehlendes Partial → FileNotFoundError mit includierender Datei;
    Zyklus/Tiefe → ValueError. Partials unter ``_*``-Verzeichnissen bleiben vom
    aktiven Prompt-Index ausgeschlossen (``_is_excluded``) — sie sind Fragmente.

    Syntax nach Handlebars-Partials-Kanon (``{{> partial}}`` — etabliert,
    nicht erfunden). Bewusst KEIN Template-Engine-Rendering: Prompt-Bodies
    stecken voller ``{{…}}``-Literale (str.format-Escapes für JSON-Beispiele),
    die Jinja & Co. evaluieren würden. Fail loud: fehlendes Partial →
    FileNotFoundError mit includierender Datei; Zyklus/Tiefe → ValueError.
    Partials unter ``_*``-Verzeichnissen bleiben vom aktiven Prompt-Index
    ausgeschlossen (``_is_excluded``) — sie sind Fragmente.

    Code-Fences (```/~~~) werden NICHT angetastet — die Include-Syntax darf
    in Beispielblöcken stehen, ohne aufgelöst zu werden (``_split_fences``).
    """
    base = Path(base_dir)

    def _resolve(rel: str) -> str | None:
        p = base / rel
        if not p.is_file():
            raise FileNotFoundError(
                f"include '{{>{rel}}}' nicht gefunden unter {base} (Syntax: {{{{> pfad.md}}}} relativ zum Paket-Root)"
            )
        key = str(p.resolve())
        if key in _stack:
            _chain = " -> ".join(list(_stack[-3:]) + [key])
            raise ValueError(f"include-Zyklus: {rel} (Stack: {_chain})")
        if len(_stack) >= _MAX_INCLUDE_DEPTH:
            raise ValueError(f"include-Tiefe > {_MAX_INCLUDE_DEPTH} bei {rel}")
        part = p.read_text(encoding="utf-8")
        kopf, body = _split_frontmatter(part)  # Partial-Frontmatter (Version) bleibt draußen
        return resolve_includes(body, base, _stack + (key,), fuer=fuer).rstrip("\n") if _gilt_fuer(kopf, fuer) else None

    lines: list[str] = []
    for line, resolvable in _split_fences(text):
        rel = _include_path_of(line) if resolvable else None
        if rel is None:
            lines.append(line)
        elif (block := _resolve(rel)) is not None:
            lines.append(block + "\n")
    return "".join(lines)


# ── public API ───────────────────────────────────────────────────────────
def load_prompt(name: str, *, package: str | None = None, fuer: str = "") -> str:
    """Load a workflow prompt by basename (or literal path). First matching tier wins.

    Within a package tree the basename is resolved recursively (prompts may live in
    functional subdirs); ``README.md``/``_*``/``docs`` are excluded.

    ``fuer`` names the Prüfanweisung in use: included blocks whose frontmatter lists ``nur_fuer`` without it are left out.
    """
    # tier 1 — literal path
    p = Path(name).expanduser()
    if p.is_file():
        raw = p.read_text(encoding="utf-8")
        return resolve_includes(raw, p.parent, fuer=fuer) if "{{>" in raw else raw

    # "package/name" shorthand
    if "/" in name and package is None:
        head, tail = name.split("/", 1)
        if head in ("agentos", "strukt2meta", "pdf2md"):
            package, name = head, tail

    stem = name.removesuffix(".md")
    ns = package or ""
    env = _env_path("KONTEXT_PROMPTS_DIR")
    clone = _clone_dir()
    bundled = _bundled_dir(package)

    # ordered tiers — each resolves <stem>.md anywhere under its package tree
    tiers: list[tuple[str, Path | None]] = [
        ("KONTEXT_PROMPTS_DIR", _resolve_pkg_dir(env, ns) if env else None),
        ("clone", _resolve_pkg_dir(clone, ns) if clone else None),
        ("cwd", Path("prompts")),
        ("bundled", bundled),
    ]
    searched = []
    for label, pkg_dir in tiers:
        if pkg_dir is None:
            continue
        # Subpath support: 'flow/step' resolves directly under the package tree
        # (basename index only matches bare stems, so try the literal path first).
        direct = pkg_dir / f"{stem}.md"
        path = direct if direct.is_file() else _resolve_in_dir(pkg_dir, stem)
        searched.append(f"[{label}] {pkg_dir}")
        if path is not None:
            if label == "bundled":
                _warn_bundled(stem, package)
            raw = path.read_text(encoding="utf-8")
            # Includes relativ zum Paket-Root des jeweiligen Tiers
            base = path.parent if path.parent.name == pkg_dir.name and path.parent != pkg_dir else pkg_dir
            return resolve_includes(raw, base, fuer=fuer) if "{{>" in raw else raw

    raise FileNotFoundError(
        f"workflow prompt {stem!r} (package={package or '?'}) not found. Searched:\n  "
        + "\n  ".join(searched)
    )


def _fill(text: str, werte: dict[str, object]) -> str:
    """``{{name}}`` durch ``werte[name]``; zerlegt statt ersetzt, damit Klammern in einem Wert stehen bleiben."""
    if not werte:
        return text
    kopf, *teile = text.split("{{")
    paare = [t.split("}}", 1) for t in teile]
    return kopf + "".join(f"{werte[name.strip()]}{rest}" for name, rest in paare)


def load_text(name: str, *, package: str | None = None, **werte: object) -> str:
    """Text eines Prompts ohne Kopf; mit ``werte`` werden seine Platzhalter ``{{name}}`` gefüllt (fehlt einer: ``KeyError``)."""
    return _fill(_split_frontmatter(load_prompt(name, package=package))[1].strip(), werte)


def load_question(name: str, *, package: str | None = None, **werte: object) -> dict:
    """Frage an ein Entscheidungsmodell, fertig für ``decide``: ``{"type", "instructions", "criteria"}``.

    Die Antworten stehen als ``antworten`` ({Antwort: was sie heißt}) im Kopf der Datei, der Text ist der Rest. So liegen
    Frage und Antworten im Prompt-Repo und nicht im Code oder in der Konfiguration eines Pakets. ``werte`` füllt
    Platzhalter wie bei :func:`load_text`. Ohne ``antworten`` ein ``ValueError``.
    """
    kopf, text = _split_frontmatter(load_prompt(name, package=package))
    antworten = (yaml.safe_load(kopf) or {}).get("antworten")
    if not isinstance(antworten, dict) or not antworten:
        raise ValueError(f"Frage '{name}' nennt im Kopf keine Antworten")
    return {"type": "choice", "instructions": _fill(text.strip(), werte), "criteria": {str(k): str(v) for k, v in antworten.items()}}


def get_prompt_set_info() -> dict:
    """Snapshot of the live prompt set: source, version, commit, per-prompt table."""
    env = _env_path("KONTEXT_PROMPTS_DIR")
    clone = _clone_dir()
    root = env or clone
    source = "KONTEXT_PROMPTS_DIR" if env else ("clone" if clone else "bundled")

    version = commit = None
    if root and (root / "VERSION").is_file():
        for line in (root / "VERSION").read_text().splitlines():
            if line.startswith("commit:"):
                commit = line.split(":", 1)[1].strip()
            if line.startswith("built_at:"):
                version = line.split(":", 1)[1].strip()
    elif root and (root / ".git").exists():
        # Plain git checkout (no VERSION file — that's bundle-only): derive
        # version/commit from git so the version endpoint reports something.
        try:
            import subprocess
            commit = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip()[:12] or None
            version = subprocess.run(
                # commit DATE as the built_at analog (a checkout has no tags;
                # the hash alone would just duplicate `commit`)
                ["git", "-C", str(root), "log", "-1", "--format=%cI"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip() or None
        except Exception:
            pass

    prompts: list[dict] = []
    if root and root.is_dir():
        for ns in ("agentos", "strukt2meta", "pdf2md"):
            pkg_dir = _resolve_pkg_dir(root, ns)
            if not pkg_dir:
                continue
            for md in _active_prompts(pkg_dir):
                rel = str(md.relative_to(root))
                try:
                    text = md.read_text(encoding="utf-8")
                    if "{{>" in text:
                        text = resolve_includes(text, pkg_dir)
                except OSError:
                    continue
                head = _git_head_text(root, rel)
                # Symmetrie (Fix 2026-11-09, „welche 5 geändert??"): der
                # Working-Text wird mit aufgelösten Includes gefingert, der
                # HEAD-Text bisher RAW — jede {{>-Prompt war dadurch perma-
                # nent „lokal geändert", trotz sauberem Checkout (pi5: 5/5
                # Treffer hatten Includes, 0 ohne). HEAD-Text ebenfalls
                # resolve_n — wie es der kontext-prompts-CLI (Z.181f) schon
                # immer macht.
                if head is not None and "{{>" in head:
                    head = resolve_includes(head, pkg_dir)
                prompts.append(
                    {
                        "name": rel,
                        "version": _get_version(text) or "",
                        "source": source,
                        "sha256": _semantic_fingerprint(text)[:12],
                        "modified": head is not None
                        and _semantic_fingerprint(text) != _semantic_fingerprint(head),
                    }
                )

    return {
        "source": source,
        "version": version,
        "commit": commit,
        "path": str(root) if root else None,
        "count": len(prompts),
        "prompts": prompts,
    }
