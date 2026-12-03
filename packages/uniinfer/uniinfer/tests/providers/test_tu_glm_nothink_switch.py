"""Denk-Schalter-Logik im TU-Provider — generisch im Code, Modellspezifika
aus config/thinking_switches.json (Issue uniinfer-tu-nothink-pin-schadet-glm-5-3).

- Union-Injektion: bei „aus“ werden BEIDE Schreibweisen (enable_thinking,
  thinking) gesetzt, auch wenn der Aufrufer eine selbst gesetzt hat — eine
  Schreibweise allein ist nicht portabel über Reasoning-Familien (DeepSeek
  liest thinking, Qwen enable_thinking; vLLM reasoning_outputs docs).
- Template-Soft-Switch (NO_THINK vor der ersten User-Message): NUR für Modelle
  aus thinking_switches.json (live verifiziert). glm-5.3-744b-experimental
  ist dort NICHT gelistet — sein Template liest keinen Soft-Switch (vLLM
  #54744), der Pin trieb es in 8/12 Aufrufen denkend in die Token-Grenze.
"""

from __future__ import annotations

from uniinfer.core import ChatCompletionRequest, ChatMessage
from uniinfer.providers.tu import TUProvider

# Echtes Soft-Switch-Token aus dem Provider beziehen (nicht raten):
NO_THINK = TUProvider._NOTHINK_PIN_PREFIX if hasattr(TUProvider, "_NOTHINK_PIN_PREFIX") else None
_PINNED = "glm-5.2-744b-preview"  # in thinking_switches.json
_UNPINNED = "glm-5.3-744b-experimental"  # Template kennt keinen Switch


def _payload(model: str, **kw) -> dict:
    provider = TUProvider(api_key="test-key")
    req = ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="Sag: OK")],
        max_tokens=32,
        **kw,
    )
    return provider._prepare_payload(req)


# --- Pin: nur gelistete Modelle ------------------------------------------- #

def test_pinned_model_reasoning_off_prepends_nothink():
    p = _payload(_PINNED, chat_template_kwargs={"enable_thinking": False})
    first_user = p["messages"][0]
    assert first_user["content"].startswith(NO_THINK)
    assert "Sag: OK" in first_user["content"]
    # Knob bleibt zustzlich drin (Familien, die ihn lesen)
    assert p["chat_template_kwargs"]["enable_thinking"] is False


def test_pinned_model_reasoning_effort_none_prepends_nothink():
    p = _payload(_PINNED, reasoning_effort="none")
    assert p["messages"][0]["content"].startswith(NO_THINK)


def test_unpinned_glm53_bekommt_keinen_pin():
    # Kern des Fixes: glm-5.3-744b-experimental wird NICHT gepinnt, obwohl
    # ein Denk-Schalter auf "aus" steht (frher glm-5*-Prfix im Code).
    p = _payload(_UNPINNED, reasoning_effort="none")
    assert p["messages"][0]["content"] == "Sag: OK"


def test_unpinned_glm53_knob_off_kein_pin():
    p = _payload(_UNPINNED, chat_template_kwargs={"enable_thinking": False})
    assert p["messages"][0]["content"] == "Sag: OK"


def test_ohne_reasoning_off_unangetastet():
    p = _payload(_PINNED)
    assert p["messages"][0]["content"] == "Sag: OK"


def test_qwen_bekommt_keinen_prompt_switch():
    # qwen liest enable_thinking — kein Pin im Prompt
    p = _payload("qwen-3.6-35b", chat_template_kwargs={"enable_thinking": False})
    assert p["messages"][0]["content"] == "Sag: OK"
    assert p["chat_template_kwargs"]["enable_thinking"] is False


def test_nothink_nicht_doppelt():
    provider = TUProvider(api_key="test-key")
    req = ChatCompletionRequest(
        model=_PINNED,
        messages=[ChatMessage(role="user", content=NO_THINK + "\nSag: OK")],
        max_tokens=32,
        chat_template_kwargs={"enable_thinking": False},
    )
    p = provider._prepare_payload(req)
    assert p["messages"][0]["content"].count(NO_THINK) == 1


def test_system_prompt_bleibt_user_wird_geswitched():
    provider = TUProvider(api_key="test-key")
    req = ChatCompletionRequest(
        model=_PINNED,
        messages=[
            ChatMessage(role="system", content="Du bist ein Extraktor."),
            ChatMessage(role="user", content="Extrahiere: X"),
        ],
        max_tokens=32,
        chat_template_kwargs={"enable_thinking": False},
    )
    p = provider._prepare_payload(req)
    assert p["messages"][0]["content"] == "Du bist ein Extraktor."
    assert p["messages"][1]["content"].startswith(NO_THINK)


# --- Union-Injektion: beide Schreibweisen immer komplett ------------------- #

def test_off_union_vollstaendig_ohne_caller_knob():
    p = _payload("qwen-3.8-27b", reasoning_effort="none")
    ctk = p["chat_template_kwargs"]
    assert ctk["enable_thinking"] is False
    assert ctk["thinking"] is False


def test_off_union_ergaenzt_caller_schreibweise():
    # Kern des Fixes 2: Aufrufer setzt NUR enable_thinking — thinking kommt
    # trotzdem dazu (DeepSeek liest thinking; ohne Ergnzung 98 s Denk-Loop).
    p = _payload("deepseek-v4", reasoning_effort="none",
                 chat_template_kwargs={"enable_thinking": False})
    ctk = p["chat_template_kwargs"]
    assert ctk["enable_thinking"] is False
    assert ctk["thinking"] is False


def test_off_union_wert_des_aufrufers_gewinnt():
    p = _payload("deepseek-v4", reasoning_effort="none",
                 chat_template_kwargs={"thinking": True})
    ctk = p["chat_template_kwargs"]
    assert ctk["thinking"] is True  # Escape-Hatch: Aufrufer-Wert bleibt
    assert ctk["enable_thinking"] is False  # andere Schreibweise ergnzt
