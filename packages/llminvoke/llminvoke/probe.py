"""Aktive Offline-Probe (ADR 0024): prüft jedes Modell, das diese Box nutzen kann.

Die passive Erkennung (``_merke_ausfall`` in ``call_llm``/``decide``) bemerkt einen Ausfall erst, wenn
eine echte Anfrage daran scheitert — die zahlt dann den Timeout. Die Probe läuft per Timer je Box,
schickt jedem Modell der Rollen und Pins den kleinsten Aufruf seiner Oberfläche (Chat bzw. System-One)
und schreibt das Ergebnis in denselben Box-Merker: Ausfall → die Box überspringt das Modell sofort,
Erfolg → hebt die Sperre auf (der „halboffene“ Versuch des Circuit-Breaker-Musters).

Stufen (Owner 2026-12-18): übernimmt ein Ersatz, ist für den Nutzer alles in Ordnung — eine neue Sperre ist ein
HINWEIS, nur im Status. ALARM nur, wenn eine ganze Kette neu ausfällt (kein Ersatz mehr).

Verlauf: jede Runde eine Zeile je Box (``verlauf_datei``), daraus das Zeitdiagramm (``--verlauf``, health llm).
Texte, Timeout, Verlauf, Diagramm: ``default.probe`` im Katalog. Aufruf: ``python -m llminvoke.probe [--json|--verlauf]``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from llminvoke import (
    _get_openai_client,
    _merke_ausfall,
    _merke_erfolg,
    _systemone_post,
    model_outages,
)
from llminvoke.config import (
    ALARM,
    HINWEIS,
    ModelRef,
    _load_registry,
    classify_error,
    emit_alarm,
    get_model_info,
    resolve_model,
    resolve_probe_policy,
    rollen,
)


@dataclass
class Ziel:
    """Ein Modell mit dem Endpunkt, über den die Box es erreicht."""
    modell: str
    base_url: str | None
    bearer: str | None
    bare_model: bool


@dataclass
class Befund:
    modell: str
    ok: bool
    art: str            # "ok" oder die Fehlerart (classify_error)
    sekunden: float
    meldung: str = ""


def _aufloesungen() -> list:
    """Die aufgelöste Konfiguration jeder Aufgabe dieser Box (Standard zuerst), mit Overlay und Flottendatei."""
    reg = _load_registry()
    slots: list[tuple[str | None, str | None]] = [(None, None)]
    for paket, pc in (reg.get("packages") or {}).items():
        slots.append((paket, None))
        slots.extend((paket, t) for t in (pc.get("tasks") or {}))
    return [resolve_model(package=paket, task=aufgabe) for paket, aufgabe in slots]


def ketten() -> list[tuple[str, ...]]:
    """Jede Kette, die eine Aufgabe oder Rolle dieser Box nutzt — ohne Doppelte."""
    out = {tuple(str(r) for r in cfg.chain) for cfg in _aufloesungen()}
    out |= {tuple(k) for k in rollen().values()}
    return sorted(out)


def ziele() -> list[Ziel]:
    """Jedes Modell, das eine Aufgabe dieser Box erreichen kann: alle Ketten aller Aufgaben (mit
    Box-Overlay und Flottendatei) plus jede Rolle — in Reihenfolge, ohne Doppelte."""
    out: dict[str, Ziel] = {}
    aufl = _aufloesungen()
    standard = aufl[0]
    for cfg in aufl:
        for ref in cfg.chain:
            out.setdefault(str(ref), Ziel(str(ref), cfg.base_url, cfg.bearer, cfg.bare_model))
    for kette in rollen().values():
        for m in kette:
            out.setdefault(m, Ziel(m, standard.base_url, standard.bearer, standard.bare_model))
    return list(out.values())


# ── Verlauf ────────────────────────────────────────────────────────────────────────────────────

def verlauf_datei() -> Path | None:
    """Verlauf der Box; LLMINVOKE_PROBE_VERLAUF setzt ihn, unter pytest nur so (wie der Ausfall-Merker)."""
    explicit = os.environ.get("LLMINVOKE_PROBE_VERLAUF")
    if explicit or os.environ.get("PYTEST_CURRENT_TEST"):
        return Path(explicit) if explicit else None
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "llminvoke/probe-verlauf.jsonl"


def verlauf() -> list[dict]:
    """Runden ``{"ts", "befunde": {modell: "ok" | Fehlerart}}``, älteste zuerst."""
    pfad = verlauf_datei()
    if not pfad or not pfad.exists():
        return []
    out = []
    for zeile in pfad.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(zeile)
        except ValueError:
            continue
        if isinstance(e, dict) and isinstance(e.get("befunde"), dict):
            out.append(e)
    return out


def _verlauf_schreiben(runde: dict, behalten_s: float) -> list[dict]:
    """Runde anhängen, Älteres als ``behalten_s`` verwerfen; Rückgabe: der Verlauf vor dieser Runde."""
    pfad = verlauf_datei()
    alt = verlauf()
    if not pfad:
        return alt
    neu = [e for e in alt if runde["ts"] - float(e.get("ts", 0)) <= behalten_s] + [runde]
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in neu), encoding="utf-8")
    tmp.replace(pfad)
    return alt


# ── Zeitdiagramm ───────────────────────────────────────────────────────────────────────────────

ZEICHEN = {"ok": "█", "aus": "▁", "gemischt": "▄", "leer": "·"}
_FARBE = {"ok": "\033[32m", "aus": "\033[31m", "gemischt": "\033[33m", "leer": "\033[2m"}


def aus_seit(eintraege: list[dict], modell: str) -> float | None:
    """Seit wann ein Modell durchgehend ausfällt (erste Fehlrunde nach dem letzten Erfolg); None = läuft."""
    seit = None
    for e in eintraege:
        art = e["befunde"].get(modell)
        if art is None:
            continue
        seit = None if art == "ok" else (seit or float(e["ts"]))
    return seit


def _takt(eintraege: list[dict]) -> float:
    """Typischer Abstand zweier Runden (Median) — so lange gilt ein Befund im Diagramm."""
    abstaende = sorted(float(b["ts"]) - float(a["ts"]) for a, b in zip(eintraege, eintraege[1:]))
    return abstaende[len(abstaende) // 2] if abstaende else 0.0


def zeitdiagramm(eintraege: list[dict], *, stunden: float, spalten: int, jetzt: float | None = None,
                 farbe: bool = False) -> list[str]:
    """Je Modell eine Zeile: ein Zeichen je Zeitabschnitt (█ antwortet, ▁ aus, ▄ teils, · keine Probe)."""
    jetzt = jetzt or time.time()
    start, breite = jetzt - stunden * 3600, stunden * 3600 / spalten
    modelle: list[str] = []
    for e in eintraege:
        modelle.extend(m for m in e["befunde"] if m not in modelle)
    if not modelle:
        return ["  (noch kein Verlauf — die Probe schreibt ihn je Runde)"]
    namen = max(len(m) for m in modelle)

    def malen(art: str) -> str:
        return f"{_FARBE[art]}{ZEICHEN[art]}\033[0m" if farbe else ZEICHEN[art]

    achse = [" "] * spalten
    for i in range(0, spalten, max(6, spalten // 6)):  # etwa sechs Zeitmarken, mindestens eine Marke breit
        marke = time.strftime("%H:%M", time.localtime(start + i * breite))
        if i + len(marke) <= spalten:
            achse[i:i + len(marke)] = marke
    zeilen = [f"  {'':<{namen}}  {''.join(achse)}"]
    gilt = _takt(eintraege) * 1.5  # ein Befund gilt bis zur nächsten Runde (mit Spiel); danach: keine Probe
    for m in modelle:
        felder: list[list[bool]] = [[] for _ in range(spalten)]
        runden = [(float(e["ts"]), e["befunde"][m] == "ok") for e in eintraege if m in e["befunde"]]
        for i in range(spalten):
            von, bis = start + i * breite, start + (i + 1) * breite
            felder[i] = [ok for ts, ok in runden if von <= ts < bis]
            if not felder[i]:  # keine Runde in diesem Abschnitt: der letzte Befund, solange er gilt
                vorher = [(ts, ok) for ts, ok in runden if ts < von]
                if vorher and von - vorher[-1][0] <= gilt:
                    felder[i] = [vorher[-1][1]]
        zeile = "".join(malen("leer" if not f else "ok" if all(f) else "aus" if not any(f) else "gemischt")
                        for f in felder)
        seit = aus_seit(eintraege, m)
        offen = seit is not None and seit == float(eintraege[0]["ts"])  # schon aus, als der Verlauf begann
        rest = f"  aus seit {'≤ ' if offen else ''}{time.strftime('%H:%M', time.localtime(seit))}" if seit else ""
        zeilen.append(f"  {m:<{namen}}  {zeile}{rest}")
    zeilen.append(f"  {'':<{namen}}  {ZEICHEN['ok']} antwortet  {ZEICHEN['aus']} aus  {ZEICHEN['gemischt']} teils  "
                  f"{ZEICHEN['leer']} keine Probe  (ein Zeichen = {breite / 60:.0f} min)")
    return zeilen


def pruefe(ziel: Ziel, timeout: float, chat: str, entscheidung: dict) -> Befund:
    """Kleinster Aufruf je Oberfläche; Erfolg heißt: das Modell antwortet innerhalb von ``timeout``."""
    ref = ModelRef.parse(ziel.modell)
    start = time.monotonic()
    try:
        if not ziel.base_url:
            raise RuntimeError("network_error: kein Endpunkt (base_url) für die Probe")
        if get_model_info(ziel.modell).get("surface", "chat") == "systemone":
            antwort = _systemone_post(ziel.base_url.rstrip("/") + "/systemone", ziel.bearer,
                                      {"model": ziel.modell, **entscheidung}, timeout=timeout)
            if not antwort.get("answers"):
                raise RuntimeError(f"empty_response: systemone ohne answers ({str(antwort)[:120]})")
        else:
            client = _get_openai_client(ziel.base_url, ziel.bearer).with_options(timeout=timeout, max_retries=0)
            resp = client.chat.completions.create(
                model=ref.model if ziel.bare_model else ziel.modell,
                messages=[{"role": "user", "content": chat}],
                max_tokens=1,
            )
            if not resp.choices:
                raise RuntimeError("empty_response: keine choices")
    except Exception as exc:  # noqa: BLE001 — jede Fehlerart ist ein Befund, classify_error ordnet ein
        return Befund(ziel.modell, False, classify_error(exc), round(time.monotonic() - start, 2), str(exc)[:200])
    return Befund(ziel.modell, True, "ok", round(time.monotonic() - start, 2))


def probe() -> list[Befund]:
    """Alle Ziele prüfen, den Box-Merker setzen, die Runde in den Verlauf schreiben.

    Neue Sperre → HINWEIS (ein Ersatz übernimmt). Fällt eine ganze Kette neu aus → ALARM."""
    policy = resolve_probe_policy()
    befunde = []
    for ziel in ziele():
        b = pruefe(ziel, policy.timeout, policy.chat, policy.entscheidung)
        ref = ModelRef.parse(b.modell)
        if b.ok:
            _merke_erfolg(ref)
        else:
            vermerk = _merke_ausfall(ref, b.art, sofort=True)
            if vermerk:
                emit_alarm(HINWEIS, ref.provider, ref.model, b.art, f"Probe: {b.meldung}{vermerk}", package="probe")
        befunde.append(b)
    runde = {"ts": time.time(), "befunde": {b.modell: b.art for b in befunde}}
    vorher = _verlauf_schreiben(runde, policy.verlauf_stunden * 3600)
    letzte = vorher[-1]["befunde"] if vorher else {}
    for kette in ketten():
        if all(runde["befunde"].get(m, "ok") != "ok" for m in kette) and \
                not all(letzte.get(m, "ok") != "ok" for m in kette):
            ref = ModelRef.parse(kette[0])
            emit_alarm(ALARM, ref.provider, ref.model, runde["befunde"][kette[0]],
                       f"Probe: ganze Kette aus, kein Ersatz ({' → '.join(kette)})", package="probe")
    return befunde


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llminvoke.probe",
        description="Aktive Offline-Probe (ADR 0024): prüft jedes Modell der Rollen und Pins dieser Box mit dem "
                    "kleinsten Aufruf seiner Oberfläche und setzt den Box-Merker (Ausfall sperrt sofort, Erfolg "
                    "hebt auf). Läuft per Timer; Exit 0 auch bei ausgefallenen Modellen — die stehen im Befund.",
    )
    parser.add_argument("--json", action="store_true", help="Befunde und gesperrte Modelle als JSON")
    parser.add_argument("--verlauf", action="store_true",
                        help="nicht prüfen, nur das Zeitdiagramm aus dem Verlauf dieser Box zeigen")
    parser.add_argument("--stunden", type=float, help="Zeitraum des Diagramms (Standard: default.probe.diagramm)")
    parser.add_argument("--farbe", action="store_true", help="Diagramm farbig (ANSI)")
    args = parser.parse_args(argv)
    if args.verlauf:
        policy = resolve_probe_policy()
        for zeile in zeitdiagramm(verlauf(), stunden=args.stunden or policy.diagramm_stunden,
                                  spalten=policy.diagramm_spalten, farbe=args.farbe):
            print(zeile)
        return 0
    befunde = probe()
    gesperrt = model_outages()
    if args.json:
        print(json.dumps({"befunde": [asdict(b) for b in befunde], "gesperrt": gesperrt}, ensure_ascii=False))
        return 0
    for b in befunde:
        zeichen = "✓" if b.ok else "✗"
        rest = "" if b.ok else f"  {b.art}: {b.meldung}"
        sperre = f"  gesperrt bis {time.strftime('%H:%M', time.localtime(gesperrt[b.modell]['until']))}" \
            if b.modell in gesperrt else ""
        print(f"{zeichen} {b.modell}  {b.sekunden:.1f} s{rest}{sperre}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
