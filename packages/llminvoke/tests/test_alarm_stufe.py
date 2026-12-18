"""Stufe eines Alarms: übernimmt ein Ersatz, ist es ein Hinweis (nur Status); Alarm erst ohne Ersatz.

Owner 2026-12-18: „wenn das Ersatzmodell geht, dann ist eigentlich eh alles in Ordnung — im Status
einsehbar, aber der User muss das nicht wissen“. Die Stellen, die ein Kettenglied als ausgefallen melden,
prüfen ihre Stufe in ihren eigenen Tests: call_llm (test_retry_backup), decide (test_decide_kette),
Stream (test_stream_chain), Probe (test_probe).
"""

from llminvoke.config import ALARM, HINWEIS, alarm_stufe


def test_stufe_folgt_dem_ersatz():
    assert alarm_stufe(True) == HINWEIS
    assert alarm_stufe(False) == ALARM
