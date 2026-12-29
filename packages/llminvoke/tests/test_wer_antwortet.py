"""Wer geantwortet hat, steht am Verbrauch: Lehnt das erste Modell ab, nennt er das Ersatzmodell (2026-12-29)."""
from types import SimpleNamespace

import llminvoke
from llminvoke.config import ModelRef

ERSTES, ERSATZ = ModelRef(provider="a", model="erstes"), ModelRef(provider="b", model="ersatz")


def _chunk():
    return SimpleNamespace(usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, choices=[])


def test_strom_nennt_das_glied_das_antwortete():
    for ref in (ERSTES, ERSATZ):
        ereignisse = list(llminvoke._member_events(_chunk(), iter(()), ref, replay=False, package=None, client=None, state={"clean": True}))
        assert [p["modell"] for k, p in ereignisse if k == "usage"] == [str(ref)]


def test_aufruf_nennt_das_ersatzmodell(monkeypatch):
    monkeypatch.setattr(llminvoke, "_kette", lambda cfg: [ERSTES, ERSATZ])
    monkeypatch.setattr(llminvoke, "_try_model", lambda ref, *a, **k: ("ja", _chunk()) if ref is ERSATZ else (None, None))
    text, usage = llminvoke.call_llm_with_usage("x", package="agentos", task="stepOrchestrateDoc")
    assert text == "ja" and usage["modell"] == str(ERSATZ)


def test_overlay_dreht_das_denken_ohne_widerspruch(tmp_path, monkeypatch):
    """Die Verstoßform: Katalog „aus“, Overlay „low“, und beide Schalter reisten zum Server."""
    overlay = tmp_path / "models.yml"
    overlay.write_text("packages:\n  agentos:\n    thinking: 'off'\n    tasks:\n      stepOrchestrateDoc:\n        thinking: low\n", encoding="utf-8")
    monkeypatch.setenv("KONTEXT_MODELS_YML", str(overlay))
    for aufgabe, an in (("stepOrchestrateDoc", True), ("stepRoute", False)):
        cfg = llminvoke.resolve_model(package="agentos", task=aufgabe)
        ref = ModelRef(provider="hab", model="qwen4-35b")
        assert llminvoke._glied_kwargs(ref, cfg, cfg.request_kwargs)["chat_template_kwargs"]["enable_thinking"] is an
