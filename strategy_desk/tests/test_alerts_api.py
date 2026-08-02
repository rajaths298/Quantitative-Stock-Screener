"""Desk integration of the opportunity scanner: state assembly + the shared store.

Offline and deterministic; exercises the same functions the /api/scan route calls,
without HTTP plumbing (matching the suite's function-level style).
"""

from __future__ import annotations

from strategy_desk import server, store
from swing_harness.opportunity import alerts as opp_alerts

_UNIVERSE = ["A1", "B2", "C3", "D4", "E5", "F6"]


def test_state_includes_scan_section(tmp_path):
    data = store.load(str(tmp_path / "missing-desk.json"))          # empty desk doc
    state = server._state(data, alerts_path=str(tmp_path / "missing-alerts.json"))
    assert "scan" in state and state["scan"] is None                 # present, empty


def test_offline_scan_persists_and_appears_in_state(tmp_path):
    alerts_path = str(tmp_path / "opportunity_alerts.json")
    scan = opp_alerts.run_scan(universe=_UNIVERSE, offline=True, threshold=0.0,
                               top=3, store_path=alerts_path)
    assert scan["alerts"]

    data = store.load(str(tmp_path / "desk.json"))
    state = server._state(data, alerts_path=alerts_path)
    assert state["scan"]["as_of"] == scan["as_of"]
    assert [a["ticker"] for a in state["scan"]["alerts"]] \
        == [a["ticker"] for a in scan["alerts"]]
    assert state["scan"]["banner"]                                   # non-goal banner rides along
