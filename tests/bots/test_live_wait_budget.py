"""Regression for #125337: the live Bot Chat reply-wait budget is configurable.

One hard-coded 300s covered BOTH legs of a live delivery (queue wait + reply production), so agent
work outliving it settled its mailbox receipt after every waiter had exited — the reply stranded in
a settled ticket nobody reads again. When ``bot_mode.live_wait_seconds`` is SET, every live-wait lane
resolves its budget through ``bots.dm_delivery.live_wait_seconds`` (one budget spanning queue wait +
reply wait, so the lanes cannot drift); when it is UNSET, every lane keeps its own default — the
gateway routes' historical 300s, no deadline at all for a live-owned ``/v1`` run, and the local DM
runner's 30-minute cap polled in 300-second windows.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest


@pytest.fixture
def bot_mode_cfg(monkeypatch):
    """Point the lazy config read at a mutable dict — the seam production resolves.

    ``live_wait_seconds`` late-imports ``bots.relay._bot_mode_cfg`` inside the call, so patching the
    defining module's attribute is where production reads.
    """
    from bots import relay

    cfg: dict = {}
    monkeypatch.setattr(relay, "_bot_mode_cfg",
                        lambda key, *, loader: (cfg.get("bot_mode") or {}).get(key))
    return cfg


# ── the knob ────────────────────────────────────────────────────────────────

def test_unset_knob_resolves_to_none(bot_mode_cfg):
    """Unset -> None: every lane falls back to its own built-in budget."""
    from bots.dm_delivery import live_wait_seconds

    assert live_wait_seconds() is None


def test_configured_budget_is_read_from_the_real_config_file(tmp_path, monkeypatch):
    """Through the real loader: ``bot_mode.live_wait_seconds`` in the profile's config.yaml is what
    the lanes get, and an unset key in a real file reads as None."""
    import hermes_yaml as yaml

    from bots.dm_delivery import live_wait_seconds

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"bot_mode": {"live_wait_seconds": 1234}}), encoding="utf-8")
    assert live_wait_seconds() == 1234.0
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"bot_mode": {"turn_wait_seconds": 5}}), encoding="utf-8")
    assert live_wait_seconds() is None


def test_configured_budget_overrides_every_lane(bot_mode_cfg):
    from bots.dm_delivery import live_wait_seconds

    bot_mode_cfg["bot_mode"] = {"live_wait_seconds": 7200}
    assert live_wait_seconds() == 7200.0


@pytest.mark.parametrize("value", ["5m", "", "30m", float("inf"), float("nan"), -1, True, [300]])
def test_invalid_configured_budget_resolves_to_none(bot_mode_cfg, value):
    from bots.dm_delivery import live_wait_seconds

    bot_mode_cfg["bot_mode"] = {"live_wait_seconds": value}
    assert live_wait_seconds() is None


# ── gateway routes: peer DM / session chat ─────────────────────────────────

def _legacy_door_waiter(monkeypatch, seen: list) -> None:
    """A receipt that settles on the first await through the legacy mailbox door, recording the
    timeout the route passed."""
    import bots.live_delivery as live

    async def fake_await_async(home, delivery_id, timeout, **kwargs):
        seen.append(timeout)
        return {"status": "settled", "delivery_id": delivery_id, "reply": "late reply"}

    monkeypatch.setattr(live, "await_delivery_async", fake_await_async)


def test_session_chat_route_waits_the_configured_budget(bot_mode_cfg, monkeypatch):
    """``_await_live_bot_chat_receipt`` derives its deadline from the CONFIGURED budget, not the
    module constant."""
    from gateway.platforms import api_server

    bot_mode_cfg["bot_mode"] = {"live_wait_seconds": 5400}
    seen: list[float] = []
    _legacy_door_waiter(monkeypatch, seen)
    adapter = SimpleNamespace(gateway_runner=SimpleNamespace())
    result = asyncio.run(api_server.APIServerAdapter._await_live_bot_chat_receipt(
        adapter, "/tmp/no-such-home", {"status": "queued", "delivery_id": "d" * 64}))
    # The route passes its remaining wall budget: a few microseconds under 5400 is the right shape.
    assert seen == [pytest.approx(5400.0, abs=0.5)]
    assert result["status"] == "settled"


def test_session_chat_route_unset_keeps_the_300s_budget(bot_mode_cfg, monkeypatch):
    from gateway.platforms import api_server

    seen: list[float] = []
    _legacy_door_waiter(monkeypatch, seen)
    adapter = SimpleNamespace(gateway_runner=SimpleNamespace())
    result = asyncio.run(api_server.APIServerAdapter._await_live_bot_chat_receipt(
        adapter, "/tmp/no-such-home", {"status": "queued", "delivery_id": "d" * 64}))
    assert seen == [pytest.approx(300.0, abs=0.5)]
    assert result["status"] == "settled"


# ── /v1 runs driven by a live Bot Chat owner ───────────────────────────────

def _live_run(adapter, record):
    from gateway.platforms import api_server_runs as runs_mod

    queue: asyncio.Queue = asyncio.Queue()
    adapter._run_streams["run-1"] = queue
    launch = runs_mod._RunLaunch(
        adapter, "run-1", queue, "bot-chat", None, True, "ping", [], False, agent_kwargs={},
        request_profile=None)
    return runs_mod, launch, queue


def _terminal_status(adapter, queue):
    events = [e for e in (queue.get_nowait() for _ in range(queue.qsize())) if e]
    return adapter._run_statuses["run-1"], events


def test_live_owned_run_unset_has_no_deadline(bot_mode_cfg, monkeypatch):
    """Unset knob: the run hands ``None`` to the waiter — it follows the chat's receipt with no
    deadline, exactly as before the knob existed (a 300s fallback would turn every five-minute
    live-owner turn into a cancelled run)."""
    import bots.live_delivery as live
    from gateway.config import PlatformConfig
    from gateway.platforms import api_server

    seen: list = []

    async def pending_then_settled(home, delivery_id, timeout, **kwargs):
        seen.append(timeout)
        return {"status": "settled", "delivery_id": delivery_id, "reply": "PONG"}

    monkeypatch.setattr(live, "await_delivery_async", pending_then_settled)
    adapter = api_server.APIServerAdapter(PlatformConfig(enabled=True))
    runs_mod, launch, queue = _live_run(adapter, None)
    asyncio.run(runs_mod._execute_run_via_live_owner(
        adapter, launch, "/tmp/no-such-home", {"delivery_id": "d" * 32, "status": "claimed"},
        _api_server=None))
    status, _events = _terminal_status(adapter, queue)
    assert seen == [None]
    assert status["status"] == "completed"


def test_live_owned_run_configured_expiry_is_not_a_cancellation(bot_mode_cfg, monkeypatch):
    """Set knob, authority-backed delivery: the configured budget reaches the authority waiter, and
    a turn still running past it ends the run ``failed`` with ``live_wait_expired`` and the
    delivery id — not ``cancelled`` (which only a stop or a shutdown reports)."""
    from gateway.config import PlatformConfig
    from gateway.platforms import api_server, api_server_bot_chat

    bot_mode_cfg["bot_mode"] = {"live_wait_seconds": 90}
    seen: list = []

    async def receipt_still_pending(authority, record, timeout, *, should_stop=None):
        seen.append(timeout)
        return dict(record, status="claimed")

    monkeypatch.setattr(api_server_bot_chat, "await_peer_receipt", receipt_still_pending)
    # An admission id plus a live session authority routes the wait through ``await_peer_receipt``.
    monkeypatch.setattr(api_server_bot_chat, "_authority", lambda runner: object())
    adapter = api_server.APIServerAdapter(PlatformConfig(enabled=True))
    runs_mod, launch, queue = _live_run(adapter, None)
    record = {"delivery_id": "e" * 32, "status": "claimed", "admission_id": "adm-1"}
    asyncio.run(runs_mod._execute_run_via_live_owner(
        adapter, launch, "/tmp/no-such-home", record, _api_server=None))
    status, events = _terminal_status(adapter, queue)
    assert seen == [90.0]
    assert status["status"] == "failed"
    assert status["reason"] == "live_wait_expired"
    assert "live_wait_seconds (90s)" in status["error"]
    assert status["delivery_id"] == "e" * 32
    assert status["interrupted"] is False
    assert [e["event"] for e in events] == ["run.failed"]


def test_live_owned_run_stop_during_the_configured_wait_is_still_a_cancellation(bot_mode_cfg, monkeypatch):
    from gateway.config import PlatformConfig
    from gateway.platforms import api_server, api_server_bot_chat

    bot_mode_cfg["bot_mode"] = {"live_wait_seconds": 90}
    adapter = api_server.APIServerAdapter(PlatformConfig(enabled=True))

    async def stopped_while_waiting(authority, record, timeout, *, should_stop=None):
        adapter._stopping_run_ids.add("run-1")
        return dict(record, status="claimed")

    monkeypatch.setattr(api_server_bot_chat, "await_peer_receipt", stopped_while_waiting)
    monkeypatch.setattr(api_server_bot_chat, "_authority", lambda runner: object())
    runs_mod, launch, queue = _live_run(adapter, None)
    asyncio.run(runs_mod._execute_run_via_live_owner(
        adapter, launch, "/tmp/no-such-home",
        {"delivery_id": "e" * 32, "status": "claimed", "admission_id": "adm-1"}, _api_server=None))
    status, events = _terminal_status(adapter, queue)
    assert status["status"] == "cancelled"
    assert "reason" not in status
    assert [e["event"] for e in events] == ["run.cancelled"]


# ── the ``hermes peer dm`` client's outer HTTP wait ────────────────────────

def test_peer_dm_client_waits_the_configured_budget_plus_margin(bot_mode_cfg, monkeypatch, capsys):
    """The sender's own knob widens the client's 600s HTTP wait past the peer's budget, so a peer
    configured with the same budget can still answer on the call."""
    from hermes_cli.subcommands import peer as peer_mod

    seen: dict = {}

    def fake_request(url, key, **kwargs):
        seen.update(kwargs)
        return {"object": "hermes.session.chat.completion", "message": {"content": "PONG"}}

    monkeypatch.setattr(peer_mod, "_ensure_bot_chat", lambda base, key: "bot-chat")
    monkeypatch.setattr(peer_mod, "_request", fake_request)
    args = SimpleNamespace(json=False)

    assert peer_mod._peer_dm(args, "hello", "mini", None, "http://peer:8642", "key") == 0
    assert seen["timeout"] == peer_mod.DM_TIMEOUT_S

    bot_mode_cfg["bot_mode"] = {"live_wait_seconds": 7200}
    capsys.readouterr()
    assert peer_mod._peer_dm(args, "hello", "mini", None, "http://peer:8642", "key") == 0
    assert seen["timeout"] == 7200 + 60

    # A budget shorter than the client default leaves the client wait alone.
    bot_mode_cfg["bot_mode"] = {"live_wait_seconds": 100}
    assert peer_mod._dm_timeout_s() == peer_mod.DM_TIMEOUT_S
