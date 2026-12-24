"""Endless-loop detection: does the end of a text only repeat itself?

Plain character comparison of the text's tail with itself, shifted by 1..N
characters — no word lists, no regex, independent of model and language.
Pure (no I/O); the stream guard feeds it and owns the consequences.

Switch, per request (header ``x-repetition-mode``) or for the whole gateway
(env ``UNIINFER_REPETITION_MODE``); the header wins:

* ``stop``   (default) — end the request and report the loop to the client
* ``report`` — only report (alarm and statistics), the answer passes unchanged
* ``off``    — no check

Limits (env):

* ``UNIINFER_REPETITION_MIN_CHARS``   — repeated text before a loop is called.
  Default 4000: 735 real documents and answers
  (17 M characters, padded tables, dot leaders) gave 0 false alarms, at 600
  there were 6.
* ``UNIINFER_REPETITION_MAX_PATTERN`` — longest repeated unit. Default 800:
  a model explaining an empty list repeated three sentences (500 characters) up to the
  output limit; from 849 on a nearly empty scanned table gave a false alarm.
* ``UNIINFER_REPETITION_MIN_REPEATS`` — repeats of that unit. Default 10.
* ``UNIINFER_REPETITION_JSON_BLANKS`` — for answers under a JSON contract: raw
  white space with a tab or line break in it. Default 300. Inside a JSON string
  those are escaped, so a raw run only stands between fields and carries
  nothing. At 22-32 characters/s the 4000 above took up to 198 s (2026-12-24).
"""
from __future__ import annotations

import logging
import os
from typing import Any

from uniinfer.errors import ProviderError

REPETITION_LOOP = "repetition_loop"  # error type and code, contract with llminvoke
MODE_HEADER = "x-repetition-mode"
STOP, REPORT, OFF = MODES = ("stop", "report", "off")
logger = logging.getLogger("uniioai_proxy")
_CHECK_EVERY = 200  # new characters between two checks


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, "")))
    except ValueError:
        return default


def repetition_mode(requested: str | None = None) -> str:
    """The mode in force: the request's own wish, else the gateway's setting."""
    for source, value in ((MODE_HEADER, requested), ("UNIINFER_REPETITION_MODE", os.getenv("UNIINFER_REPETITION_MODE"))):
        value = (value or "").strip().lower()
        if value in MODES:
            return value
        if value:
            logger.warning("%s: unknown mode ignored (allowed: %s)", source, ", ".join(MODES))
    return STOP


class RepetitionLoopError(ProviderError):
    """A complete answer that ended in an endless loop — never relayed as 200."""

    def __init__(self, provider_model: str):
        super().__init__(loop_message(provider_model), status_code=502)

    @property
    def payload(self) -> dict[str, Any]:
        return loop_payload(str(self))


def loop_message(provider_model: str) -> str:
    return f"Repetition loop: {provider_model} repeated itself endlessly, answer discarded"


def loop_payload(message: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": REPETITION_LOOP, "code": REPETITION_LOOP}}


class LoopWatch:
    """Follows the channels of one answer (content, thinking, each tool call)."""

    def __init__(self, json_answer: bool = False) -> None:
        self._json_blanks = _env_int("UNIINFER_REPETITION_JSON_BLANKS", 300) if json_answer else 0
        self.min_chars = _env_int("UNIINFER_REPETITION_MIN_CHARS", 4000)
        self.max_pattern = _env_int("UNIINFER_REPETITION_MAX_PATTERN", 800)
        self.min_repeats = max(2, _env_int("UNIINFER_REPETITION_MIN_REPEATS", 10))
        self._window = max(self.min_chars, self.max_pattern * self.min_repeats)
        self._tail: dict[str, str] = {}
        self._unchecked: dict[str, int] = {}

    def feed(self, channel: str, text: Any) -> bool:
        """Takes new text of a channel; True once its end is an endless loop."""
        if not isinstance(text, str) or not text:
            return False
        tail = self._tail.get(channel, "") + text
        unchecked = self._unchecked.get(channel, 0) + len(text)
        looping = False
        if unchecked >= _CHECK_EVERY:
            unchecked = 0
            looping = self._loops(tail) or (channel == "content" and self._blank_json(tail))
        self._tail[channel] = tail[-self._window:]
        self._unchecked[channel] = unchecked
        return looping

    def feed_delta(self, delta: dict) -> bool:
        """Takes one chat delta (or a complete message) in OpenAI shape."""
        found = [
            self.feed("content", delta.get("content")),
            self.feed("thinking", delta.get("reasoning_content") or delta.get("thinking")),
        ]
        for position, call in enumerate(delta.get("tool_calls") or []):
            if isinstance(call, dict):
                arguments = (call.get("function") or {}).get("arguments")
                found.append(self.feed(f"tool-{call.get('index', position)}", arguments))
        return any(found)

    def _blank_json(self, text: str) -> bool:
        blanks = text[len(text.rstrip()):]
        return bool(self._json_blanks) and len(blanks) >= self._json_blanks and bool(blanks.strip(" "))

    def _loops(self, text: str) -> bool:
        for size in range(1, self.max_pattern + 1):
            span = max(size * self.min_repeats, self.min_chars)
            if span > len(text):
                return False
            if text[-1] == text[-1 - size] and text[-span + size:] == text[-span:-size]:
                return True
        return False


def json_contract(extra: dict | None) -> bool:
    """True when the request binds the answer to JSON (OpenAI ``response_format``)."""
    kind = (extra or {}).get("response_format")
    return isinstance(kind, dict) and str(kind.get("type") or "").startswith("json")


def response_loops(response: Any, json_answer: bool = False) -> bool:
    """True when a complete (non-streaming) answer ends in an endless loop."""
    message = getattr(response, "message", None)
    if message is None:
        return False
    return LoopWatch(json_answer).feed_delta({
        "content": message.content,
        "thinking": getattr(response, "thinking", None),
        "tool_calls": message.tool_calls,
    })
