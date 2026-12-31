"""Tests for kontextprompts.loader — 5-tier resolution + observability."""
import os
import sys
from pathlib import Path

import pytest

# allow running without install: add the package dir to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from promptloader import get_prompt_set_info, load_prompt  # noqa: E402
from promptloader.loader import (  # noqa: E402
    _get_version,
    _semantic_fingerprint,
    _split_frontmatter,
)

ROUTE = "---\nversion: '1.4'\n---\nYou are a router. Pick the best doc.\n"


@pytest.fixture
def fake_clone(tmp_path, monkeypatch):
    """A fake kontext-prompts clone wired in via $KONTEXT_PROMPTS_DIR."""
    clone = tmp_path / "kontext-prompts"
    (clone / "agentos").mkdir(parents=True)
    (clone / "strukt2meta").mkdir()
    (clone / "agentos" / "routeQuery.md").write_text(ROUTE, encoding="utf-8")
    (clone / "agentos" / "extractFacts.md").write_text(
        "---\nversion: '0.2'\n---\nExtract facts.\n", encoding="utf-8"
    )
    (clone / "VERSION").write_text("commit: abc123\nbuilt_at: 2026-07-18T00:00:00Z\n")
    monkeypatch.setenv("KONTEXT_PROMPTS_DIR", str(clone))
    return clone


def test_literal_path(tmp_path):
    f = tmp_path / "x.md"
    f.write_text("hello", encoding="utf-8")
    assert load_prompt(str(f)) == "hello"


def test_env_override_resolves(fake_clone):
    assert "router" in load_prompt("routeQuery", package="agentos")


def test_package_name_shorthand(fake_clone):
    assert "router" in load_prompt("agentos/routeQuery")


def test_strip_md_suffix(fake_clone):
    assert "router" in load_prompt("routeQuery.md", package="agentos")


def test_not_found_lists_searched(fake_clone):
    with pytest.raises(FileNotFoundError) as exc:
        load_prompt("nope", package="agentos")
    assert "KONTEXT_PROMPTS_DIR" in str(exc.value)


def test_get_prompt_set_info(fake_clone):
    info = get_prompt_set_info()
    assert info["source"] == "KONTEXT_PROMPTS_DIR"
    assert info["commit"] == "abc123"
    names = {p["name"] for p in info["prompts"]}
    assert "agentos/routeQuery.md" in names
    route = next(p for p in info["prompts"] if p["name"] == "agentos/routeQuery.md")
    assert route["version"] == "1.4"
    assert len(route["sha256"]) == 12


def test_version_none_when_no_frontmatter(fake_clone):
    (fake_clone / "strukt2meta" / "plain.md").write_text("no frontmatter here", encoding="utf-8")
    info = get_prompt_set_info()
    plain = next(p for p in info["prompts"] if p["name"] == "strukt2meta/plain.md")
    assert plain["version"] == ""


def test_recursive_resolution(fake_clone):
    """A prompt in a functional subdir resolves by basename (ADR 0002)."""
    (fake_clone / "agentos" / "retrieval").mkdir()
    (fake_clone / "agentos" / "retrieval" / "deep.md").write_text("deep prompt", encoding="utf-8")
    assert load_prompt("deep", package="agentos") == "deep prompt"


def test_skip_rules(fake_clone):
    """README.md, _* dirs, docs/ are excluded from the active set."""
    (fake_clone / "agentos" / "README.md").write_text("bucket readme", encoding="utf-8")
    (fake_clone / "agentos" / "_draft").mkdir()
    (fake_clone / "agentos" / "_draft" / "wip.md").write_text("wip", encoding="utf-8")
    (fake_clone / "agentos" / "docs").mkdir()
    (fake_clone / "agentos" / "docs" / "guide.md").write_text("guide", encoding="utf-8")
    names = {p["name"] for p in get_prompt_set_info()["prompts"]}
    assert "agentos/README.md" not in names
    assert not any("_draft" in n for n in names)
    assert not any("agentos/docs/" in n for n in names)
    # README/_draft/docs are NOT resolvable as prompts
    import pytest
    with pytest.raises(FileNotFoundError):
        load_prompt("guide", package="agentos")


def test_uniqueness_invariant(fake_clone, monkeypatch):
    """Two prompts with the same basename in a package → FileNotFoundError."""
    (fake_clone / "agentos" / "retrieval").mkdir()
    (fake_clone / "agentos" / "retrieval" / "dup.md").write_text("a", encoding="utf-8")
    (fake_clone / "agentos" / "extract").mkdir()
    (fake_clone / "agentos" / "extract" / "dup.md").write_text("b", encoding="utf-8")
    # clear any cached index for this clone's agentos dir
    from promptloader.loader import _INDEX_CACHE
    _INDEX_CACHE.pop(str(fake_clone / "agentos"), None)
    with pytest.raises(FileNotFoundError, match="not unique"):
        load_prompt("dup", package="agentos")


def test_fingerprint_excludes_version(fake_clone):
    """Bumping version must NOT change the semantic fingerprint."""
    from promptloader.loader import _semantic_fingerprint

    a = "---\nversion: '1.0'\n---\nbody\n"
    b = "---\nversion: '2.0'\n---\nbody\n"
    assert _semantic_fingerprint(a) == _semantic_fingerprint(b)
    assert _semantic_fingerprint(a) != _semantic_fingerprint("---\nversion: '1.0'\n---\nbody-changed\n")


def test_modified_drift(fake_clone):
    """modified=True only on a real semantic change vs HEAD (not a version-only bump)."""
    import subprocess

    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "init", "-q"], cwd=fake_clone, check=True)
    subprocess.run(["git", "add", "-A"], cwd=fake_clone, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=fake_clone, check=True, env=env)

    def route():
        return next(p for p in get_prompt_set_info()["prompts"] if p["name"] == "agentos/routeQuery.md")

    # clean tree → nothing modified
    assert route()["modified"] is False

    # semantic body change → modified
    (fake_clone / "agentos" / "routeQuery.md").write_text(
        "---\nversion: '1.4'\n---\nDIFFERENT body\n", encoding="utf-8"
    )
    assert route()["modified"] is True

    # version-only change (body restored) → fingerprint matches HEAD → not modified
    (fake_clone / "agentos" / "routeQuery.md").write_text(ROUTE, encoding="utf-8")
    assert route()["modified"] is False


# ── HR-False-Positive (Fund 2026-10-08, jurisin_guide.md) ──────────────
# python-frontmatter splitet `---`-Paare mitten im Dokument (Markdown-HR!)
# als "Frontmatter" → Abschnitt als YAML-Str → AttributeError in
# _get_version → prompts-tree 500 am Worker. Vertrag: FM nur am Anfang.

GUIDE_WITH_HR = (
    "# jurisin_guide.md — Leitfaden\n\n"
    "Dieser Leitfaden richtet sich an Juristen.\n\n"
    "---\n\n"
    "## 1. Was ist eine FAP-Prüfspezifikation?\n\n"
    "Eine FAP-Prüfspezifikation (`jurisin.`) beschreibt Normen.\n\n"
    "---\n\n## 2. Workflow\n\nSchritt 1.\n"
)


def test_hr_pairs_midfile_are_not_frontmatter():
    front, body = _split_frontmatter(GUIDE_WITH_HR)
    assert front == ""
    assert body == GUIDE_WITH_HR
    assert _get_version(GUIDE_WITH_HR) is None
    # Fingerprint darf nicht werfen und muss stabil sein
    assert _semantic_fingerprint(GUIDE_WITH_HR) == _semantic_fingerprint(GUIDE_WITH_HR)


def test_leading_frontmatter_still_detected():
    txt = "---\nversion: '0.9'\n---\nBody mit --- drin.\n\n---\n\nmehr\n"
    front, body = _split_frontmatter(txt)
    assert front.strip() == "version: '0.9'"
    assert _get_version(txt) == "0.9"


def test_scalar_yaml_frontmatter_tolerated():
    # echtes Leading-FM, aber scalar (yaml.safe_load → str): keine Version, kein Crash
    txt = "---\nirgend ein freier Text\n---\nBody\n"
    assert _get_version(txt) is None
    _semantic_fingerprint(txt)  # darf nicht werfen


def test_fingerprint_golden_stable():
    # GOLDEN: Fingerprints füttern das PA-„modified"-Flag — ein Refactor darf
    # sie für gültige Prompts NIEMALS ändern (sonst alles plötzlich modified).
    # Wert eingefroren 2026-10-08 nach checks-Gate-Fix (33f0651-Nachfolger),
    # äquivalenz-geprüft gegen 0.1.9 über alle 121 realen Kontext-prompts-Dateien.
    txt = "---\nversion: '1.4'\n---\nYou are a router. Pick the best doc.\n"
    assert (
        _semantic_fingerprint(txt)
        == "d2f7adc3ef2c3740723359742b258b07508a30e02a637d4e26c19cb0ba587b30"
    )
    assert _get_version(txt) == "1.4"


def test_modified_symmetrisch_bei_includes(tmp_path, monkeypatch):
    """Fix 2026-11-09 („welche 5 geändert??"): modified vergleicht Working-
    Text (Includes aufgelöst) gegen HEAD-Text — vorher RAW. Folge: jede
    {{>-Prompt war permanent „lokal geändert", obwohl der Checkout sauber
    war (pi5: alle 5 Treffer hatten Includes, keine ohne)."""
    from pathlib import Path
    import promptloader.loader as L

    root = tmp_path
    pkg = root / "agentos"
    (pkg / "d").mkdir(parents=True)
    inc = pkg / "d" / "base.md"
    inc.write_text("---\nversion: '1.0'\n---\ngemeinsamer Baustein\n")
    p = pkg / "d" / "prompt.md"
    p.write_text("---\nversion: '1.0'\n---\n{{> d/base.md}}\neigener Text\n")

    # Working-File == HEAD (sauberer Checkout): modified MUSS False sein
    monkeypatch.setattr(
        L, "_git_head_text",
        lambda _root, rel: (root / rel).read_text(encoding="utf-8"),
    )
    monkeypatch.setenv("KONTEXT_PROMPTS_DIR", str(root))
    info = L.get_prompt_set_info()
    if info:
        entry = next(x for x in info["prompts"] if x["name"].endswith("prompt.md"))
        assert entry["modified"] is False, (
            "sauberer Checkout mit Includes darf nicht als geändert gelten"
        )


def test_frage_mit_antworten(tmp_path):
    """Frage und Antworten kommen aus einer Datei; ohne Antworten ist es keine Frage."""
    from promptloader import load_question

    f = tmp_path / "frage.md"
    f.write_text("---\nversion: '1.0'\nantworten:\n  ja: stimmt\n  nein: stimmt nicht\n---\n\nStimmt es?\n", encoding="utf-8")
    assert load_question(str(f)) == {"type": "choice", "instructions": "Stimmt es?", "criteria": {"ja": "stimmt", "nein": "stimmt nicht"}}
    f.write_text("---\nversion: '1.0'\n---\nStimmt es?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Antworten"):
        load_question(str(f))


def test_load_text_fuellt_platzhalter_und_laesst_klammern_in_werten_stehen(tmp_path):
    from promptloader import load_question, load_text

    f = tmp_path / "auftrag.md"
    f.write_text("---\nversion: '1.0'\nantworten:\n  ja: stimmt\n---\n\nA {{eins}} B {{ zwei }} C\n", encoding="utf-8")
    assert load_text(str(f), eins="{{zwei}} }}", zwei=2) == "A {{zwei}} }} B 2 C"
    assert load_text(str(f)) == "A {{eins}} B {{ zwei }} C"
    assert load_question(str(f), eins="x", zwei="y")["instructions"] == "A x B y C"
    with pytest.raises(KeyError):
        load_text(str(f), eins="x")
