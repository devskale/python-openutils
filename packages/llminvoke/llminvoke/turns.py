"""Schrittbudget für Agenten: Modell und Werkzeuge im Wechsel, mit Ende.

Jede Agenten-Schleife führt ein ``TurnBudget``. Regeln und Texte stehen in ``default.turns`` (models.yml):

- ``start`` Schritte sind frei. Danach fragt der Agent das Modell, wie viele es noch braucht und wofür
  (Werkzeug ``more_turns``); ``ceiling`` ist das Ende für jeden Lauf.
- Derselbe Aufruf mit demselben Ergebnis bringt nichts Neues: ab dem zweiten Mal ein Hinweis an das
  Modell, beim ``repeats``-ten Mal ist es ein Endloslauf (``TurnLoop``).

    budget = TurnBudget()
    while True:
        frage = budget.begin()              # None oder die Rückfrage; wirft TurnLimit
        ...                                 # Modell fragen; bei frage nur MORE_TURNS anbieten
        result += budget.observe(call, result)   # "" oder Hinweis; wirft TurnLoop
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .config import TurnPolicy, resolve_turn_policy

__all__ = ["MORE_TURNS", "MORE_TURNS_SCHEMA", "TurnBudget", "TurnLimit", "TurnLoop", "TurnPolicy", "resolve_turn_policy"]

MORE_TURNS = "more_turns"
MORE_TURNS_SCHEMA = {
    "type": "function",
    "function": {
        "name": MORE_TURNS,
        "description": "Fordert weitere Schritte an, wenn für die Antwort noch etwas fehlt.",
        "parameters": {
            "type": "object",
            "properties": {
                "count": {"type": "integer", "description": "Anzahl der Schritte, die noch nötig sind"},
                "missing": {"type": "string", "description": "Was noch fehlt und wie du es findest"},
            },
            "required": ["count", "missing"],
        },
    },
}


class TurnLimit(RuntimeError):
    """Das Schrittbudget ist aufgebraucht, ohne dass eine Antwort vorliegt."""


class TurnLoop(RuntimeError):
    """Der Agent wiederholt denselben Aufruf und bekommt immer dasselbe Ergebnis."""


class TurnBudget:
    """Zählt die Schritte eines Agentenlaufs, gewährt Nachschlag und erkennt Endlosläufe."""

    def __init__(self, policy: TurnPolicy | None = None) -> None:
        self.policy = policy or resolve_turn_policy()
        self.used = 0
        self.limit = min(self.policy.start, self.policy.ceiling)
        self._seen: Counter[str] = Counter()

    def begin(self) -> str | None:
        """Vor jedem Schritt. ``None`` = weiterarbeiten, Text = Rückfrage an das Modell (dann nur ``MORE_TURNS`` anbieten)."""
        if self.used >= self.policy.ceiling:
            raise TurnLimit(f"Keine Antwort nach {self.used} Schritten (Obergrenze)")
        self.used += 1
        if self.used <= self.limit:
            return None
        return self.policy.ask.format(used=self.used - 1, left=self.policy.ceiling - self.used)

    def extend(self, count: Any) -> int:
        """Nachschlag, wie vom Modell gewünscht, höchstens bis zur Obergrenze. Liefert die gewährte Anzahl."""
        try:
            wanted = max(1, int(count))
        except (TypeError, ValueError):
            wanted = self.policy.start
        self.limit = min(self.used + wanted, self.policy.ceiling)
        return self.limit - self.used

    def observe(self, call: Any, result: Any) -> str:
        """Nach jedem Werkzeugaufruf. Liefert den Hinweis für das Modell (oft leer); wirft ``TurnLoop``."""
        key = json.dumps([call, result], sort_keys=True, default=str, ensure_ascii=False)
        self._seen[key] += 1
        n = self._seen[key]
        if n >= self.policy.repeats:
            raise TurnLoop(f"Endloslauf: {n}-mal derselbe Aufruf mit demselben Ergebnis: {str(call)[:200]}")
        return self.policy.hint if n > 1 else ""
