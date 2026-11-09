"""End of a distributed run: the delayed manager cleanup must only unpublish ITS OWN manager.

Back-to-back queued runs: run 2 publishes its manager a fraction of a second after run 1 ends; run 1's
cleanup thread (waiting for its workers to go silent) must not clear it. Also covers the facade getter."""
import os
import sys
import threading
import types
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import generation_orchestrator as go  # preloaded by tests/conftest.py
import distribution


class _Mgr:
    def __init__(self, workers):
        self._lock = threading.Lock()
        self._workers = workers


class _Clock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


class _Routes:
    """Stands in for the facade: which manager the routes serve, and whether clear was called."""
    def __init__(self, published):
        self.published = published
        self.cleared = 0

    def get(self):
        return self.published

    def clear(self):
        self.cleared += 1
        self.published = None


def _run(manager, routes, clock, **kw):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(go.distribution, "get_active_manager", routes.get, raising=False)
        mp.setattr(go.distribution, "clear_active_manager", routes.clear, raising=False)
        return go._release_manager_when_workers_silent(manager, sleep=clock.sleep, now=clock.now, **kw)


def test_own_manager_is_cleared_once_its_workers_went_silent():
    clock = _Clock()
    mgr = _Mgr({"w1": {"last_heartbeat": clock.t - 5}})      # heard from 5 s ago: still alive
    routes = _Routes(published=mgr)
    assert _run(mgr, routes, clock) is True
    assert routes.cleared == 1 and routes.published is None
    # alive at the first two polls (10 s, 20 s), silent for >30 s at the third
    assert clock.sleeps == [10, 10, 10]


def test_a_newer_runs_manager_is_left_alone():
    clock = _Clock()
    old = _Mgr({"w1": {"last_heartbeat": clock.t - 100}})
    new = _Mgr({})
    routes = _Routes(published=new)                          # run 2 already published its own
    assert _run(old, routes, clock) is False
    assert routes.cleared == 0 and routes.published is new


def test_already_unpublished_is_not_cleared_again():
    clock = _Clock()
    old = _Mgr({})
    routes = _Routes(published=None)
    assert _run(old, routes, clock) is False
    assert routes.cleared == 0


def test_no_workers_means_one_poll_then_clear():
    clock = _Clock()
    mgr = _Mgr({})
    routes = _Routes(published=mgr)
    assert _run(mgr, routes, clock) is True
    assert clock.sleeps == [10]


def test_a_worker_that_never_goes_silent_is_given_up_after_max_polls():
    clock = _Clock()
    mgr = _Mgr({"w1": {"last_heartbeat": 0}})

    class Chatty(_Mgr):
        pass
    chatty = Chatty({"w1": {}})

    def now():
        chatty._workers["w1"]["last_heartbeat"] = clock.t     # a heartbeat every poll
        return clock.t
    routes = _Routes(published=chatty)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(go.distribution, "get_active_manager", routes.get, raising=False)
        mp.setattr(go.distribution, "clear_active_manager", routes.clear, raising=False)
        assert go._release_manager_when_workers_silent(chatty, sleep=clock.sleep, now=now, max_polls=4) is True
    assert len(clock.sleeps) == 4 and routes.cleared == 1
    del mgr


def test_the_end_of_run_thread_uses_the_guarded_release():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "generation_orchestrator.py"), encoding="utf-8").read()
    assert "target=_release_manager_when_workers_silent, args=(manager,)" in src
    assert "def _delayed_manager_cleanup" not in src


# --------------------------------------------------------------------------- facade getter

def test_get_active_manager_prefers_the_companion_getter(monkeypatch):
    fake = types.SimpleNamespace(__version__="0.1.0", get_active_manager=MagicMock(return_value="M"))
    monkeypatch.setitem(sys.modules, "comfyui_uscg_distributed", fake)
    assert distribution.get_active_manager() == "M"


def test_get_active_manager_falls_back_to_the_routes_module(monkeypatch):
    routes = types.SimpleNamespace(get_distribution_manager=lambda: "from-routes")
    fake = types.SimpleNamespace(__version__="0.1.0", usrv_dist_routes=routes)
    monkeypatch.setitem(sys.modules, "comfyui_uscg_distributed", fake)
    assert distribution.get_active_manager() == "from-routes"


def test_get_active_manager_is_none_without_the_companion(monkeypatch):
    monkeypatch.delitem(sys.modules, "comfyui_uscg_distributed", raising=False)
    monkeypatch.setattr(distribution, "is_distribution_available", lambda: False)
    assert distribution.get_active_manager() is None
