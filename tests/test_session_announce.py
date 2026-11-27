"""Run start: the sampler names the dashboards wired to its dashboard_html output in the queued
prompt, so only those (in the tab that queued the run) switch session and follow it."""
from tests.test_random_seeds_setting import _load_sampler_node


def test_linked_dashboards_finds_only_dashboards_wired_to_this_sampler():
    prompt = {
        "5": {"class_type": "UltimateSamplerGrid", "inputs": {}},
        "7": {"class_type": "UltimateGridDashboard", "inputs": {"dashboard_html": ["5", 0], "session_name": "old"}},
        "8": {"class_type": "UltimateGridDashboard", "inputs": {"session_name": "browsing-another"}},
        "9": {"class_type": "UltimateGridDashboard", "inputs": {"dashboard_html": ["6", 0]}},
        "3:12": {"class_type": "UltimateGridDashboard", "inputs": {"dashboard_html": ["5", 0]}},
    }
    m = _load_sampler_node()
    assert m.linked_dashboards(prompt, "5") == ["7", "3:12"]
    assert m.linked_dashboards(prompt, 5) == ["7", "3:12"]
    assert m.linked_dashboards(None, "5") == []


def test_prompt_hidden_input_does_not_change_the_cache_hash():
    m = _load_sampler_node()
    cls = m.UltimateSamplerGrid if hasattr(m, "UltimateSamplerGrid") else next(
        v for v in vars(m).values() if isinstance(v, type) and hasattr(v, "run_tests"))
    base = {"configs_json": "[]", "session_name": "s"}
    a = cls.IS_CHANGED(**base, prompt={"1": {"x": 1}})
    b = cls.IS_CHANGED(**base, prompt={"1": {"x": 2}})
    assert a == b
