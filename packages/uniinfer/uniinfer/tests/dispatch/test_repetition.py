"""Endless loops and abandoned requests, over real sockets: scripted upstream → proxy → client."""
import asyncio
import json
import random
import string
import time

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from uniinfer.completion import Target
from uniinfer.proxy_services import stream_guard
from uniinfer.proxy_services.repetition import (
    MODE_HEADER,
    REPETITION_LOOP,
    LoopWatch,
    repetition_mode,
)
from uniinfer.tests.conftest import fake_plan


def _words(n: int) -> str:
    return " ".join("".join(random.choices(string.ascii_lowercase, k=random.randint(2, 12))) for _ in range(n))


SENTENCE = _words(12) + ". "
LOOPS = {
    "spaces": " ",
    "newline_indent": "\n        ",
    "word": _words(1) + " ",
    "sentence": SENTENCE,
    "paragraph": "".join(_words(12) + ". " for _ in range(6)),
    "json_row": '{"zeile": "B1", "wert": null}, ',
}


def _loops(text: str, step: int) -> bool:
    watch = LoopWatch()
    return any([watch.feed("content", text[i:i + step]) for i in range(0, len(text), step)])


@pytest.mark.parametrize("step", [1, 7, 5000])
@pytest.mark.parametrize("unit", LOOPS.values(), ids=LOOPS)
def test_every_kind_of_loop_is_found_however_it_is_cut(unit, step):
    assert _loops(_words(50) + unit * (9000 // len(unit) + 1), step)


@pytest.mark.parametrize("text", [
    "| " + " " * 1500 + " | x |\n",
    "|" + "-" * 3000 + "|\n",
    "\n".join(f"{_words(3)} {'.' * 120} {n}" for n in range(200)),
    ",\n".join(json.dumps({"zeile": f"B{n}", "art": "position", "abweichung": "keine"}) for n in range(400)),
    "\n".join(f"| {n} |  |  |  |  |  |" for n in range(2000)),
    "0" * 2000,
], ids=["padded_cell", "rule", "dot_leaders", "json_rows", "empty_cells", "zeros"])
def test_long_regular_text_is_no_loop(text):
    assert not _loops(text, 40)


@pytest.mark.parametrize("unit", ["\t", "\n", "\n  "])
def test_json_answer_stops_early_in_blanks_between_fields(unit):
    text = '{"zeile": "B1",' + unit * 400
    watch = LoopWatch(json_answer=True)
    assert any([watch.feed("content", c) for c in text])
    assert not _loops(text, 1)


@pytest.mark.parametrize("text", [
    json.dumps({"zitat": "| " + " " * 1500 + " | x |"}),
    json.dumps({"zitat": "a" + "\t" * 600 + "b"}),
    json.dumps([{"zeile": n, "werte": [1, 2]} for n in range(200)], indent=8),
], ids=["padded_quote", "escaped_tabs", "indented"])
def test_regular_json_is_no_loop(text):
    watch = LoopWatch(json_answer=True)
    assert not any([watch.feed("content", c) for c in text])


def test_mode_order_request_then_gateway_then_default(monkeypatch):
    monkeypatch.delenv("UNIINFER_REPETITION_MODE", raising=False)
    assert repetition_mode() == "stop"
    monkeypatch.setenv("UNIINFER_REPETITION_MODE", "report")
    assert (repetition_mode(), repetition_mode("OFF"), repetition_mode("nonsense")) == ("report", "off", "report")


# ── end to end ──────────────────────────────────────────────────────────

BUDGET = 3000  # chunks the model would write if nobody stopped it


class Upstream:
    """OpenAI-shaped model server: repeats one delta until its budget or until it is hung up on."""

    def __init__(self, delta: dict, chunks: int = BUDGET):
        self.delta, self.chunks, self.sent, self.running = delta, chunks, 0, 0
        self.app = FastAPI()
        self.app.post("/v1/chat/completions")(self.answer)

    async def answer(self, request: Request):
        self.running += 1
        if not (await request.json()).get("stream"):
            try:
                for _ in range(self.chunks):
                    if await request.is_disconnected():
                        break
                    self.sent += 1
                    await asyncio.sleep(0.001)
            finally:
                self.running -= 1
            message = {"role": "assistant", "content": self.delta.get("content", "") * self.chunks}
            return JSONResponse({"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": {}})
        return StreamingResponse(self.stream(), media_type="text/event-stream")

    async def stream(self):
        try:
            for _ in range(self.chunks):
                self.sent += 1
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': self.delta}]})}\n\n"
                await asyncio.sleep(0.001)
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            self.running -= 1

    def is_released(self) -> bool:
        end = time.monotonic() + 3
        while self.running and time.monotonic() < end:
            time.sleep(0.05)
        return not self.running and self.sent < self.chunks


@pytest.fixture()
def alarms(monkeypatch):
    seen = []
    monkeypatch.setattr(stream_guard, "emit_guard_alarm", lambda kind, *a: seen.append(kind))
    return seen


@pytest.fixture()
def gateway(live_server, use_plan, monkeypatch):
    """Proxy in front of an upstream; returns the chat URL."""
    from uniinfer.proxy_app import app

    def start(upstream: Upstream) -> str:
        url = live_server(upstream.app)
        use_plan(fake_plan(target=Target("openai@m", "fake-key", f"{url}/v1"), model="openai@m"))
        return f"{live_server(app)}/v1/chat/completions"

    return start


def _ask(url, *, stream, mode=None, timeout=30):
    headers = {"Authorization": "Bearer t", **({MODE_HEADER: mode} if mode else {})}
    body = {"model": "openai@m", "messages": [{"role": "user", "content": "hi"}], "stream": stream}
    return httpx.stream("POST", url, headers=headers, json=body, timeout=timeout)


def _events(url, mode=None) -> list[dict]:
    with _ask(url, stream=True, mode=mode) as r:
        return [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: {")]


@pytest.mark.parametrize("delta", [
    {"content": " " * 20},
    {"reasoning_content": SENTENCE},
    {"tool_calls": [{"index": 0, "function": {"arguments": "\\n    "}}]},
], ids=["answer", "thinking", "tool_arguments"])
def test_stream_loop_is_cut_reported_and_ended_at_the_provider(gateway, alarms, delta):
    upstream = Upstream(delta)
    events = _events(gateway(upstream))
    assert (events[-1]["error"]["code"], events[-1]["error"]["type"]) == (REPETITION_LOOP, REPETITION_LOOP)
    assert not any((e.get("choices") or [{}])[0].get("finish_reason") for e in events)
    assert upstream.is_released() and alarms == [REPETITION_LOOP]


@pytest.mark.parametrize("mode, alarmed", [("report", [REPETITION_LOOP]), ("off", [])])
def test_the_request_can_choose_to_let_it_pass(gateway, alarms, mode, alarmed):
    upstream = Upstream({"content": " " * 20}, chunks=500)
    events = _events(gateway(upstream), mode)
    assert not any("error" in e for e in events)
    assert sum(len(e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices")) == 20 * 500
    assert alarms == alarmed


def test_complete_answer_that_loops_is_never_a_200(gateway, alarms):
    url = gateway(Upstream({"content": " " * 20}, chunks=500))
    with _ask(url, stream=False) as r:
        r.read()
        assert (r.status_code, r.json()["error"]["code"]) == (502, REPETITION_LOOP)
    assert alarms == [REPETITION_LOOP]


@pytest.mark.parametrize("stream", [True, False])
def test_json_contract_of_the_request_reaches_the_guard(gateway, alarms, stream):
    url = gateway(Upstream({"content": "\t" * 5}, chunks=120))
    body = {"model": "openai@m", "messages": [{"role": "user", "content": "hi"}], "stream": stream, "response_format": {"type": "json_object"}}
    assert REPETITION_LOOP in httpx.post(url, headers={"Authorization": "Bearer t"}, json=body, timeout=30).text
    assert alarms == [REPETITION_LOOP]


@pytest.mark.parametrize("stream", [True, False])
def test_client_gone_ends_the_work_at_the_provider(gateway, alarms, stream):
    upstream = Upstream({"content": SENTENCE})
    url = gateway(upstream)
    if stream:
        with _ask(url, stream=True, mode="off") as r:
            next(r.iter_lines())
    else:
        with pytest.raises(httpx.ReadTimeout):
            with _ask(url, stream=False, mode="off", timeout=0.5) as r:
                r.read()
    assert upstream.is_released()


def test_loops_are_counted_per_model():
    from uniinfer.proxy_services.stats import get_stats

    model = f"openai@{_words(1)}"
    stream_guard.report_loop(model)
    assert next(m for m in get_stats().get()["last_24h"]["per_model"] if m["model"] == model)["loops"] == 1
