"""Aktive Offline-Probe (ADR 0024): prüft jedes Modell, das diese Box nutzen kann.

Die passive Erkennung (``_merke_ausfall`` in ``call_llm``/``decide``) bemerkt einen Ausfall erst, wenn
eine echte Anfrage daran scheitert — die zahlt dann den Timeout. Die Probe läuft per Timer je Box,
schickt jedem Modell der Rollen und Pins den kleinsten Aufruf seiner Oberfläche (Chat bzw. System-One)
und schreibt das Ergebnis in denselben Box-Merker: Ausfall → die Box überspringt das Modell sofort,
Erfolg → hebt die Sperre auf (der „halboffene“ Versuch des Circuit-Breaker-Musters).

Texte, Timeout: ``default.probe`` im Katalog. Aufruf: ``python -m llminvoke.probe [--json]``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass

from llminvoke import (
    _get_openai_client,
    _merke_ausfall,
    _merke_erfolg,
    _systemone_post,
    model_outages,
)
from llminvoke.config import (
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


def ziele() -> list[Ziel]:
    """Jedes Modell, das eine Aufgabe dieser Box erreichen kann: alle Ketten aller Aufgaben (mit
    Box-Overlay und Flottendatei) plus jede Rolle — in Reihenfolge, ohne Doppelte."""
    reg = _load_registry()
    slots: list[tuple[str | None, str | None]] = [(None, None)]
    for paket, pc in (reg.get("packages") or {}).items():
        slots.append((paket, None))
        slots.extend((paket, t) for t in (pc.get("tasks") or {}))
    out: dict[str, Ziel] = {}
    standard = None
    for paket, aufgabe in slots:
        cfg = resolve_model(package=paket, task=aufgabe)
        standard = standard or cfg
        for ref in cfg.chain:
            out.setdefault(str(ref), Ziel(str(ref), cfg.base_url, cfg.bearer, cfg.bare_model))
    for kette in rollen().values():
        for m in kette:
            out.setdefault(m, Ziel(m, standard.base_url, standard.bearer, standard.bare_model))
    return list(out.values())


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
    """Alle Ziele prüfen und den Box-Merker setzen; ein Alarm, wenn ein Modell neu gesperrt wird."""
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
                emit_alarm("alarm", ref.provider, ref.model, b.art, f"Probe: {b.meldung}{vermerk}", package="probe")
        befunde.append(b)
    return befunde


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llminvoke.probe",
        description="Aktive Offline-Probe (ADR 0024): prüft jedes Modell der Rollen und Pins dieser Box mit dem "
                    "kleinsten Aufruf seiner Oberfläche und setzt den Box-Merker (Ausfall sperrt sofort, Erfolg "
                    "hebt auf). Läuft per Timer; Exit 0 auch bei ausgefallenen Modellen — die stehen im Befund.",
    )
    parser.add_argument("--json", action="store_true", help="Befunde und gesperrte Modelle als JSON")
    args = parser.parse_args(argv)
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
