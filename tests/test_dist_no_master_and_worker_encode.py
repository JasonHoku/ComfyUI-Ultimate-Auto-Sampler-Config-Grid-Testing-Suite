"""Distribution: "Do Not Run On Master" and "Encode on: Worker #N"."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import generation_orchestrator as go  # preloaded by tests/conftest.py

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _dist_body():
    with open(os.path.join(ROOT, "generation_orchestrator.py"), encoding="utf-8") as f:
        src = f.read()
    return re.search(r"\ndef _run_distributed_generation\(.*?(?=\ndef |\Z)", src, re.S).group(0)


# --- Encode on Worker #N -------------------------------------------------------------------

def test_encode_worker_url_picks_one_based_worker(monkeypatch):
    monkeypatch.setattr(go.distribution, "worker_preencode_supported", lambda: True, raising=False)
    urls = ["http://a:8188", " ", "http://b:8188 "]
    assert go._encode_worker_url({"encode_on_worker": 1}, urls) == "http://a:8188"
    assert go._encode_worker_url({"encode_on_worker": 2}, urls) == "http://b:8188"  # blanks skipped
    assert go._encode_worker_url({"encode_on_worker": "2"}, urls) == "http://b:8188"


def test_encode_worker_url_falls_back_to_master(monkeypatch):
    monkeypatch.setattr(go.distribution, "worker_preencode_supported", lambda: True, raising=False)
    urls = ["http://a:8188"]
    assert go._encode_worker_url({}, urls) is None
    assert go._encode_worker_url({"encode_on_worker": 0}, urls) is None
    assert go._encode_worker_url({"encode_on_worker": 5}, urls) is None  # worker removed since
    assert go._encode_worker_url({"encode_on_worker": "x"}, urls) is None
    assert go._encode_worker_url({"encode_on_worker": None}, urls) is None
    monkeypatch.setattr(go.distribution, "worker_preencode_supported", lambda: False, raising=False)
    assert go._encode_worker_url({"encode_on_worker": 1}, urls) is None  # old companion


def test_request_worker_preencode_is_none_without_support(monkeypatch):
    facade = sys.modules["distribution"]  # the real distribution.py (tests/conftest.py)
    monkeypatch.setattr(facade, "worker_preencode_supported", lambda: False)
    assert facade.request_worker_preencode("http://a:8188", {"configs": [{}]}) is None


def test_worker_encoding_falls_back_to_master_encoding():
    body = _dist_body()
    i_req = body.index("distribution.request_worker_preencode(")
    i_fallback = body.index("if not encoded_conditionings:\n            encoded_conditionings = _preencode_all_conditionings(")
    assert i_req < i_fallback
    assert body.index("manager.set_encoded_conditionings(encoded_conditionings)") > i_fallback


# --- Do Not Run On Master ------------------------------------------------------------------

def test_no_master_gates_the_master_claim():
    body = _dist_body()
    assert 'master_renders = not distribution_config.get("do_not_run_on_master", False)' in body
    assert "batch = manager.claim_batch_for_local(1) if master_renders else None" in body


def test_no_master_forces_model_sync_and_falls_back_without_workers():
    body = _dist_body()
    assert 'sync_models = distribution_config.get("sync_models_to_workers", False) or not master_renders' in body
    start = body.index("if not master_renders:\n            if successful_workers == 0:")
    assert "master_renders = True" in body[start:start + 300]


def test_no_master_waits_while_workers_deliver_then_takes_over():
    body = _dist_body()
    start = body.index("            if not batch:")
    branch = body[start:body.index("            _idle_since = None\n            _job_t0", start)]
    i_gate = branch.index("> dist_wait_timeout and not master_renders:")
    i_progress = branch.index('manager.get_status()["completed"] > _idle_done_mark', i_gate)
    i_takeover = branch.index("master_renders = True", i_progress)
    assert i_gate < i_progress < i_takeover < branch.index("_force_reclaim_remote(", i_takeover)


def test_builder_emits_both_settings():
    with open(os.path.join(ROOT, "config_builder_node.py"), encoding="utf-8") as f:
        src = f.read()
    assert '"do_not_run_on_master": state.get("do_not_run_on_master", False)' in src
    assert '"encode_on_worker": state.get("encode_on_worker", 0)' in src


def test_builder_ui_has_checkbox_description_and_encode_select():
    with open(os.path.join(ROOT, "web", "conf_builder", "conf-builder-distribution.js"), encoding="utf-8") as f:
        js = f.read()
    assert "Do Not Run On Master" in js
    assert "Sends models and jobs to worker(s) and receives outputs on master." in js
    assert 'encodeOnSelect.dataset.setting = "encode_on_worker"' in js
