"""Ein Strom nur aus Werkzeugaufrufen ist eine Antwort, kein leerer Strom.

Vorfall E2E 2026-12-08 (agentos E_FINANZ_003, Tool-Agent mit ``money_compare``): antwortete das Modell
ohne Text direkt mit Werkzeugaufrufen, las ``_start_stream`` den ganzen Strom auf der Suche nach Text
oder Denken, meldete „empty_response … 0 Tokens“, wiederholte und fiel auf das Backup — am Ende kam
kein Ereignis an. Direkt über das OpenAI-SDK lieferte derselbe Endpunkt 6/6 saubere Tool-Calls.
Fragmente wie vom vLLM-Gateway gestreamt (hab@qwen3.6-35b, drei parallele Aufrufe).
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llminvoke
from llminvoke import _chunk_has_payload, iter_llm_events
from llminvoke.config import ModelRef, ResolvedConfig, RetryPolicy

NS = types.SimpleNamespace


def _frag(index, id=None, name=None, args=None):
    return NS(index=index, id=id, type="function" if id else None, function=NS(name=name, arguments=args))


def _chunk(frags=None, finish=None):
    return NS(message=NS(content=None, reasoning_content=None, tool_calls_delta=frags),
              thinking=None, usage=None, finish_reason=finish)


STROM = [
    _chunk(),
    _chunk([_frag(0, "c0", "money_compare", "")]),
    _chunk([_frag(0, args='{"a": "15786285 EUR", "op": "+", ')]),
    _chunk([_frag(0, args='"b": "15285000 EUR"}')]),
    _chunk([_frag(1, "c1", "money_compare", '{"a": "31071285 EUR", "op": "+", "b": "14918771 EUR"}')]),
    _chunk(finish="tool_calls"),
]


def test_tool_call_fragment_ist_erster_token():
    assert _chunk_has_payload(STROM[1]) is True
    assert _chunk_has_payload(STROM[0]) is False


def test_iter_llm_events_liefert_die_aufrufe(monkeypatch):
    class _Prov:
        def stream_complete(self, request):
            yield from STROM

    monkeypatch.setattr(llminvoke, "create_provider", lambda provider, **kw: _Prov())
    cfg = ResolvedConfig(primary=ModelRef(provider="tu", model="qwen-test"), base_url=None, bearer="k",
                         retry=RetryPolicy(attempts=1))
    ev = list(iter_llm_events(config=cfg, messages=[{"role": "user", "content": "x"}], tools=[{"type": "function"}]))
    calls = dict(ev)["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["money_compare", "money_compare"]
    assert calls[0]["function"]["arguments"] == '{"a": "15786285 EUR", "op": "+", "b": "15285000 EUR"}'
    assert ("finish", "tool_calls") in ev
