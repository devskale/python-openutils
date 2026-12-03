#!/usr/bin/env python
"""thinking-probe — Denk-Schalter-Verhalten je Modell und Schalter, über den PROXY-Pfad.

Die dauerhafte Messung für Änderungen an der Denk-Schalter-Logik des TU-Providers
(_prepare_payload: Union-Injektion, Template-Soft-Switch-Pin aus
config/thinking_switches.json). Befördert aus den Sonden des Issues
uniinfer-tu-nothink-pin-schadet-glm-5-3 (3.12.2026); llminvoke-freie
Neufassung gegen das Gateway — der Probe-Weg ist der, dessen Logik er misst.

Je Modell × Schalter-Variante EIN Aufruf (OpenAI-kompatibel, streaming):
gemessen werden Dauer, Denk-Tokens (usage), Antwort-Zeichen, Finish-Grund und
ob die Antwort stimmt (die Aufgabe hat genau eine Lösung — sie trennt
„denkt in die Token-Grenze“ von „antwortet knapp“).

Aufruf (python-openutils/packages/uniinfer):
    uv run python scripts/thinking-probe.py                       # Default-Modelle
    uv run python scripts/thinking-probe.py --models tu@glm-5.3-744b-experimental
    uv run python scripts/thinking-probe.py --base http://127.0.0.1:8124/v1   # lokal auf amd
    uv run python scripts/thinking-probe.py --variants effort_low,effort_none --reps 3

Ergebnis: Tabelle + eine Zeile je Aufruf in thinking-probe.jsonl (inkrementell).
Exit-Code immer 0 — jedes Ergebnis ist ein Messwert; die Tabelle ist das Urteil.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import httpx

HIER = Path(__file__).resolve().parent.parent
AUSGABE = HIER / "logs" / "thinking-probe.jsonl"

DEFAULT_BASE = os.environ.get("THINKING_PROBE_BASE", "https://uniinfer.skale.dev/v1")
MODELL_DEFAULT = [
    "tu@glm-5.3-744b-experimental",   # kein Ausschalter, nur Stufen (vLLM #54744)
    "tu@deepseek-v4-vision-exp-284b",  # liest thinking, nicht enable_thinking
]

# Schalter-Varianten — Request-Body je Variante (alles, was die Provider-Logik fächert).
VARIANTEN = {
    "kein_schalter": {},
    "effort_none": {"reasoning_effort": "none"},                 # top-level → Union-Injektion
    "effort_low_ctk": {"chat_template_kwargs": {"reasoning_effort": "low"}},
    "enable_thinking_false": {"chat_template_kwargs": {"enable_thinking": False}},
    "thinking_false": {"chat_template_kwargs": {"thinking": False}},
    "beide_false": {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}},
    "effort_none_plus_enable_thinking": {                        # Union-Fall: Caller setzt eine Schreibweise
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    },
}

AUFGABE = (
    "Ein Bieter bietet 1.800 Stück zum Preis von 3,87 € je Stück; ab 2.000 Stück gelten 3,52 € je Stück. "
    "Es dürfen nur volle Packungen zu 250 Stück bestellt werden, Restmengen sind unverwertbar. "
    "Der Bedarf ist 1.800 Stück. Welche Bestellmenge ist am günstigsten, und was kostet sie? "
    "Antworte in einem Satz."
)
RICHTIG = ("2.000", "7.040")   # 8 Packungen × 3,52 €


class Frist(TimeoutError):
    pass


def _frist(_sig, _rahmen):
    raise Frist("Frist überschritten")


def resolve_grant() -> str:
    if env := os.environ.get("UNII_GRANT"):
        return env.strip()
    p = Path("~/.pi/agent/auth.json").expanduser()
    try:
        return json.loads(p.read_text())["unii"]["key"]
    except Exception as e:  # noqa: BLE001 — klarer Abbruch statt Rätsel
        sys.exit(f"thinking-probe: kein Proxy-Key (UNII_GRANT oder ~/.pi/agent/auth.json unii.key): {e}")


def parse_sse_zeile(zeile: str):
    """data:-Zeile → dict | None. [DONE] → {"done": True}."""
    if not zeile.startswith("data:"):
        return None
    daten = zeile[5:].strip()
    if daten == "[DONE]":
        return {"done": True}
    try:
        return json.loads(daten)
    except json.JSONDecodeError:
        return None


def messe(client: httpx.Client, base: str, token: str, modell: str,
          variante: str, body_extra: dict, max_tokens: int, frist_s: int) -> dict:
    body = {
        "model": modell,
        "messages": [{"role": "user", "content": AUFGABE}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **body_extra,
    }
    antwort, denken_zeichen, finish, usage = [], 0, None, None
    signal.signal(signal.SIGALRM, _frist)
    signal.alarm(frist_s)
    t0 = time.monotonic()
    try:
        with client.stream("POST", f"{base}/chat/completions", json=body,
                           headers={"Authorization": f"Bearer {token}",
                                    "Content-Type": "application/json"}) as r:
            status = r.status_code
            if status != 200:
                text = r.read().decode(errors="replace")[:160]
                return {"variante": variante, "modell": modell, "dauer_s": round(time.monotonic() - t0, 1),
                        "denk_tokens": None, "antwort_zeichen": 0, "richtig": False,
                        "finish": f"HTTP {status}: {text}"}
            for zeile in r.iter_lines():
                obj = parse_sse_zeile(zeile)
                if obj is None:
                    continue
                if obj.get("done"):
                    break
                wahl = obj.get("choices") or [{}]
                delta = (wahl[0].get("delta") or {}) if wahl else {}
                if delta.get("content"):
                    antwort.append(str(delta["content"]))
                for feld in ("reasoning", "reasoning_content"):
                    if delta.get(feld):
                        denken_zeichen += len(str(delta[feld]))
                if wahl and wahl[0].get("finish_reason"):
                    finish = wahl[0]["finish_reason"]
                if obj.get("usage"):
                    usage = obj["usage"]
    except Frist as e:
        finish = f"FRIST: {e}"
    except Exception as e:  # noqa: BLE001 — jeder Ausgang ist ein Messwert
        finish = f"FEHLER {type(e).__name__}: {str(e)[:120]}"
    finally:
        signal.alarm(0)
    dauer = round(time.monotonic() - t0, 1)
    denk = None
    if usage:
        det = (usage.get("completion_tokens_details") or {})
        denk = det.get("reasoning_tokens", usage.get("reasoning_tokens"))
    text = "".join(antwort)
    zeile = {
        "variante": variante,
        "modell": modell,
        "dauer_s": dauer,
        "denk_tokens": denk,
        "denk_zeichen": denken_zeichen,
        "antwort_zeichen": len(text),
        "richtig": all(t in text for t in RICHTIG),
        "finish": str(finish) if finish else None,
        "antwort": text[:200],
    }
    with AUSGABE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
    return zeile


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=DEFAULT_BASE, help=f"Gateway-Basis (default {DEFAULT_BASE})")
    ap.add_argument("--models", nargs="*", default=MODELL_DEFAULT, help="Modelle (tu@<id>)")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTEN),
                    help=f"Varianten aus: {','.join(VARIANTEN)}")
    ap.add_argument("--reps", type=int, default=1, help="Wiederholungen je Modell+Variante")
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("THINKING_PROBE_MAX_TOKENS", "800")))
    ap.add_argument("--deadline", type=int, default=int(os.environ.get("THINKING_PROBE_FRIST_S", "240")),
                    help="Frist je Aufruf in Sekunden")
    ap.add_argument("--timeout", type=float, default=250.0, help="httpx-Timeout in Sekunden")
    args = ap.parse_args()

    # Komma ODER Leerzeichen getrennt (--variants a,b c)
    varianten = [v for teil in args.variants for v in teil.split(",") if v]
    unbekannt = [v for v in varianten if v not in VARIANTEN]
    if unbekannt:
        sys.exit(f"thinking-probe: unbekannte Variante(n): {', '.join(unbekannt)} (bekannt: {', '.join(VARIANTEN)})")

    AUSGABE.parent.mkdir(parents=True, exist_ok=True)
    token = resolve_grant()
    print(f"thinking-probe · {args.base} · {len(args.models)} Modelle × "
          f"{len(varianten)} Varianten × {args.reps} · max_tokens {args.max_tokens} · Frist {args.deadline}s", flush=True)
    print("| Modell | Variante | Denk-Tokens | Dauer s | Antwort-Z. | richtig | Finish |", flush=True)
    print("|---|---|---|---|---|---|---|", flush=True)
    with httpx.Client(timeout=args.timeout) as client:
        for modell in args.models:
            for variante in varianten:
                for wdh in range(args.reps):
                    z = messe(client, args.base, token, modell, variante,
                              VARIANTEN[variante], args.max_tokens, args.deadline)
                    name = variante + (f" ×{wdh + 1}" if args.reps > 1 else "")
                    print(f"| {modell} | {name} | {z['denk_tokens']} | {z['dauer_s']} | "
                          f"{z['antwort_zeichen']} | {'ja' if z['richtig'] else 'NEIN'} | {z['finish']} |", flush=True)
    print("THINKING-PROBE-ENDE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
