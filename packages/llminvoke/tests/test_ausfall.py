"""Ausfall des KI-Dienstes: Einteilung der Fehler und das Warten, bis der Dienst wieder antwortet."""

import urllib.error

import pytest

import llminvoke as li
from llminvoke import ausfall
from llminvoke.config import ModelRef, RepetitionLoop, ResolvedConfig, _parse_outage, resolve_outage_policy

KETTE = [ModelRef("a", "gross"), ModelRef("b", "klein")]


@pytest.fixture
def cfg():
    return ResolvedConfig(primary=KETTE[0], backups=KETTE[1:])


@pytest.fixture
def uhr(monkeypatch):
    """Zeit, die nur durch Warten vergeht. ``uhr.bei[s]`` läuft, sobald *s* Sekunden gewartet sind."""
    class Uhr:
        jetzt, bei, pausen = 0.0, {}, []

        def sleep(self, s):
            self.pausen.append(s)
            self.jetzt += s
            for t in [t for t in self.bei if t <= self.jetzt]:
                self.bei.pop(t)()

    u = Uhr()
    u.bei, u.pausen = {}, []
    monkeypatch.setattr(ausfall.time, "monotonic", lambda: u.jetzt)
    monkeypatch.setattr(ausfall.time, "sleep", u.sleep)
    return u


class Dienst:
    """Scheitert der Reihe nach mit *fehler*, danach antwortet er."""

    def __init__(self, *fehler):
        self.fehler, self.anfragen = list(fehler), 0

    def __call__(self):
        self.anfragen += 1
        if self.fehler:
            raise self.fehler.pop(0)
        return "da"


def test_einteilung():
    assert not issubclass(li.KiAusfall, Exception)  # sonst verschluckt ihn das nächste except Exception
    assert li.als_ausfall(li.LLMChainExhausted("leer")).voruebergehend
    assert li.als_ausfall(TimeoutError("x")).voruebergehend
    assert not li.als_ausfall(urllib.error.HTTPError("http://x", 404, "fehlt", {}, None)).voruebergehend
    assert li.als_ausfall(ValueError("x")) is None and li.als_ausfall(RuntimeError("x")) is None
    with pytest.raises(li.KiAusfall):
        list(li.mit_grenze(Dienst(ConnectionError("weg"))() for _ in range(1)))


@pytest.mark.parametrize("arten, dauerhaft", [(["auth_error", "not_found"], True), (["auth_error", "timeout"], False), ([], False)])
def test_kette_ist_nur_dauerhaft_tot_wenn_jedes_glied_es_ist(arten, dauerhaft):
    assert li.als_ausfall(li.LLMChainExhausted("leer", arten=arten)).voruebergehend is not dauerhaft


@pytest.mark.parametrize("weg", ["text", "strom"])
def test_kette_meldet_die_fehlerart_ihrer_glieder(monkeypatch, cfg, weg):
    def tot(*_a, **_k):
        raise urllib.error.HTTPError("http://x", 401, "Zugang", {}, None)

    monkeypatch.setattr(li, "invoke_llm", tot)
    monkeypatch.setattr(li, "_start_stream", tot)
    with pytest.raises(li.LLMChainExhausted) as e:
        if weg == "text":
            li.call_llm("x", config=cfg, raise_on_empty=True)
        else:
            list(li.iter_llm_events(messages=[{"role": "user", "content": "x"}], config=cfg, vollstaendig=True))
    assert e.value.dauerhaft and "auth_error" in str(li.als_ausfall(e.value))


@pytest.mark.parametrize("vollstaendig", [True, False])
def test_abgebrochener_strom_ist_nur_auf_wunsch_ein_fehler(monkeypatch, cfg, vollstaendig):
    def strom():
        yield "zwei"
        raise ConnectionError("weg")

    monkeypatch.setattr(li, "_start_stream", lambda *_a, **_k: (strom(), "eins"))
    monkeypatch.setattr(li, "_chunk_events", lambda stueck: [("content", stueck)])
    gelesen = []
    try:
        for _art, text in li.iter_llm_events("x", config=cfg, vollstaendig=vollstaendig):
            gelesen.append(text)
        gemeldet = False
    except li.LLMChainExhausted as e:
        gemeldet = li.als_ausfall(e).voruebergehend
    assert gelesen == ["eins", "zwei"] and gemeldet is vollstaendig


def test_kurzer_aussetzer_wird_mit_wachsenden_pausen_ueberbrueckt(cfg, uhr):
    dienst, meldungen = Dienst(*[li.LLMChainExhausted("leer")] * 3), []
    assert li.mit_ausdauer(dienst, cfg, melden=meldungen.append) == "da"
    schritt = resolve_outage_policy().wait_step
    assert uhr.pausen == [schritt, 2 * schritt, 4 * schritt] and len(meldungen) == 3


def test_gesperrte_kette_bekommt_keine_anfrage_bis_die_probe_sie_freigibt(cfg, uhr):
    for ref in KETTE:
        li._merke_ausfall(ref, "timeout", sofort=True)
    dienst = Dienst(li.LLMChainExhausted("leer"))
    uhr.bei[200] = lambda: li._merke_erfolg(KETTE[1])  # ein Glied genügt
    assert li.mit_ausdauer(dienst, cfg) == "da"
    assert dienst.anfragen == 2 and 200 <= uhr.jetzt < 200 + 2 * resolve_outage_policy().wait_step


def test_langer_ausfall_geht_nach_der_frist_an_den_aufrufer(cfg, uhr):
    dienst = Dienst(*[li.LLMChainExhausted("leer")] * 99)
    with pytest.raises(li.KiAusfall):
        li.mit_ausdauer(dienst, cfg)
    assert uhr.jetzt <= resolve_outage_policy().wait_max and dienst.anfragen < 10


@pytest.mark.parametrize("fehler, erwartet", [
    (li.KiAusfall("Zugang", voruebergehend=False), li.KiAusfall),
    (ValueError("Programmfehler"), ValueError),
    (RepetitionLoop("a@gross"), RepetitionLoop),
])
def test_wogegen_warten_nicht_hilft_geht_sofort_durch(cfg, uhr, fehler, erwartet):
    with pytest.raises(erwartet):
        li.mit_ausdauer(Dienst(fehler), cfg)
    assert uhr.pausen == []


def test_wartezeit_steht_im_katalog():
    assert _parse_outage({"wait": {"max": 5, "step": 1}}).wait_max == 5
    with pytest.raises(ValueError, match="wait"):
        _parse_outage({"wait": {"step": 0}})
