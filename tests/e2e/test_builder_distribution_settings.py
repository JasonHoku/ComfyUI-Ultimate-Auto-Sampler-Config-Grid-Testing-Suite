"""Builder Distribution settings in a real browser: "Do Not Run On Master" and "Encode on: Worker #N".

conf-builder-distribution.js only imports conf-builder-ui-components.js (which imports utilities), so a
stub node can render the real settings section. /uscg-distribution/health answers 200 so the companion
counts as installed.
"""
import os

import pytest

if os.environ.get("USCG_REQUIRE_E2E") == "1":
    import playwright.sync_api  # noqa: F401
else:
    pytest.importorskip("playwright.sync_api")

from playwright.sync_api import expect  # noqa: E402

from config_builder_node import UltimateConfigBuilder  # noqa: E402,F401  (import check only)

pytestmark = pytest.mark.e2e

ORIGIN = "http://uscg.test"
_MOD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "web", "conf_builder")

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>dist harness</title></head>
<body style="background:#111;color:#ccc">
<div id="host"></div>
<script type="module">
import * as dist from '/conf_builder/conf-builder-distribution.js';
const host = document.getElementById('host');
const node = {
  state: null, saves: 0,
  saveState() { this.saves++; },
};
window.__node = node;
window.__render = (state) => {
  node.state = state; host.innerHTML = '';
  dist.renderDistributionSettingsSection(node, host);
};
window.__ready = true;
</script></body></html>"""


@pytest.fixture
def harness(page):
    errors = []

    def handle(route):
        req = route.request
        if not req.url.startswith(ORIGIN + "/"):
            return route.abort()
        path = req.url[len(ORIGIN):].partition("?")[0]
        if path == "/dist.html":
            return route.fulfill(status=200, content_type="text/html; charset=utf-8", body=PAGE)
        if path.startswith("/conf_builder/") and path.endswith(".js"):
            fp = os.path.join(_MOD_DIR, os.path.basename(path))
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    return route.fulfill(status=200, content_type="application/javascript", body=f.read())
        if path == "/uscg-distribution/health":
            return route.fulfill(status=200, content_type="application/json", body='{"ok": true}')
        return route.fulfill(status=404, body="")

    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("**/*", handle)
    page.goto(ORIGIN + "/dist.html")
    page.wait_for_function("window.__ready === true", timeout=15000)
    yield page
    assert errors == []


def _render(page, **state):
    base = {"distribution_enabled": True, "worker_urls": ["http://w1:8188", "http://w2:8188"]}
    base.update(state)
    page.evaluate("s => window.__render(s)", base)
    expect(page.get_by_text("Do Not Run On Master")).to_be_visible()


def test_do_not_run_on_master_checkbox_and_description(harness):
    page = harness
    _render(page)
    expect(page.get_by_text("Sends models and jobs to worker(s) and receives outputs on master.",
                            exact=False)).to_be_visible()
    box = page.locator('input[data-setting="do_not_run_on_master"]')
    expect(box).not_to_be_checked()
    box.check()
    assert page.evaluate("window.__node.state.do_not_run_on_master") is True
    box.uncheck()
    assert page.evaluate("window.__node.state.do_not_run_on_master") is False


def test_checkbox_restores_saved_state(harness):
    _render(harness, do_not_run_on_master=True)
    expect(harness.locator('input[data-setting="do_not_run_on_master"]')).to_be_checked()


def test_encode_on_select_lists_workers_and_follows_master_encoding_toggle(harness):
    page = harness
    _render(page)
    sel = page.locator('select[data-setting="encode_on_worker"]')
    expect(sel).to_be_hidden()  # only with "Use Master Text Encoding" on
    page.get_by_text("Use Master Text Encoding").click()
    expect(sel).to_be_visible()
    texts = sel.locator("option").all_inner_texts()
    assert texts == ["Master", "Worker #1 (http://w1:8188)", "Worker #2 (http://w2:8188)"]
    sel.select_option("2")
    assert page.evaluate("window.__node.state.encode_on_worker") == 2
    sel.select_option("0")
    assert page.evaluate("window.__node.state.encode_on_worker") == 0


def test_encode_on_drops_a_removed_worker(harness):
    page = harness
    _render(page, use_master_encoding=True, encode_on_worker=3)  # only 2 workers now
    sel = page.locator('select[data-setting="encode_on_worker"]')
    expect(sel).to_have_value("0")
    assert page.evaluate("window.__node.state.encode_on_worker") == 0
