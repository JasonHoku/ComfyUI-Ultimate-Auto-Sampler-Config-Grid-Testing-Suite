"""The Builder's "Load prompts" button (Global Prompts section) in a real browser.

Same harness idea as test_builder_lora_strengths.py: the Builder UI ES modules are served from the fake
origin and a stub node renders the REAL Global Prompts section (renderGlobalPromptsSection). The picker's
two requests are answered from a temporary benchmarks folder: /config_tester/list_sessions by a small
listing, and /configbuilder/session_prompts by the REAL backend (run_api.read_session_manifest +
config_utils.session_prompt_sources), so what the page shows is what Python extracts from the manifests.
"""
import importlib.util
import json
import os
import shutil
import urllib.parse

import pytest

if os.environ.get("USCG_REQUIRE_E2E") == "1":
    import playwright.sync_api  # noqa: F401
else:
    pytest.importorskip("playwright.sync_api")

from playwright.sync_api import expect  # noqa: E402

from config_utils import parse_prompt_input_nested, session_prompt_sources  # noqa: E402

pytestmark = pytest.mark.e2e

ORIGIN = "http://uscg.test"
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MOD_DIR = os.path.join(_ROOT, "web", "conf_builder")


def _load_run_api():
    spec = importlib.util.spec_from_file_location("uscg_real_run_api_lp", os.path.join(_ROOT, "run_api.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run_api = _load_run_api()

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>builder harness</title></head>
<body style="background:#111;color:#ccc">
<div id="host"></div>
<script type="module">
import * as mgmt from '/conf_builder/conf-builder-config-management.js';
const host = document.getElementById('host');
const node = {
  state: { session_name: 'my-new-run', global_positive_groups: [], global_negative: '', config_arrays: [{ name: 'A' }] },
  uiState: { globalPromptsSectionCollapsed: false, promptRawMode: {} },
  htmlContainer: host,
  saves: 0, renders: 0,
  saveState() { this.saves++; },
  renderUI() { this.renders++; host.innerHTML = ''; mgmt.renderGlobalPromptsSection(this, host); },
};
window.__node = node;
window.__setup = (patch) => { Object.assign(node.state, patch || {}); node.saves = 0; node.renders = 0; node.renderUI(); node.renders = 0; };
window.__ready = true;
</script></body></html>"""

GLOBAL_GROUPS = [["a cat", "a dog"], ["in space", "at sea"]]
T0 = 1_790_000_000  # folder mtimes: the picker lists runs newest first


def _item(i, positive, fav=False, negative="blurry"):
    return {"id": 1000 + i, "gen_index": i, "file": f"/view?filename=img_{i}.webp&type=output&subfolder=benchmarks/x/images",
            "positive": positive + ", trig", "config_positive": positive, "negative": negative,
            "config_negative": negative, "favorited": fav, "rejected": False}


def _write(base, name, manifest, mtime):
    d = os.path.join(base, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    os.utime(d, (mtime, mtime))


@pytest.fixture
def bench(tmp_path):
    base = str(tmp_path / "benchmarks")
    configs = [
        {"sampler": "euler", "positive": GLOBAL_GROUPS, "negative": "blurry", "_prompt_source": "global"},
        {"sampler": "heun", "positive": GLOBAL_GROUPS, "negative": "blurry", "_prompt_source": "global"},
        {"sampler": "dpmpp_2m", "positive": [["custom one", "custom two"]], "negative": "custom neg", "_prompt_source": "custom"},
    ]
    items = [_item(5, "custom one"), _item(4, "a dog, at sea", fav=True), _item(3, "a dog, at sea", fav=True),
             _item(2, "a cat, in space"), _item(1, "a cat, in space", fav=True), _item(0, "a cat, at sea")]
    _write(base, "run-global", {"session_name": "run-global", "items": items,
                                "meta": {"positive": "", "negative": "", "configs_json": json.dumps({"configs": configs})}}, T0 + 3000)
    scan = [_item(3, "golden hour portrait", negative="lowres"), _item(2, "misty forest path", fav=True, negative="lowres"),
            _item(1, "neon city street", negative="jpeg artifacts"), _item(0, "misty forest path", negative="lowres")]
    _write(base, "scan-old", {"session_name": "scan-old", "items": scan, "meta": {"scan_type": "directory"}}, T0 + 2000)
    _write(base, "photos-no-prompts", {"session_name": "photos-no-prompts", "meta": {},
                                       "items": [{"id": 1, "positive": "", "negative": "", "favorited": True}]}, T0 + 1500)
    big = [_item(i, f"big prompt number {i:03d}", fav=(i % 100 == 0)) for i in reversed(range(700))]
    _write(base, "big-run", {"session_name": "big-run", "items": big, "meta": {}}, T0 + 1000)
    return base


class Harness:
    def __init__(self, page, base):
        self.page = page
        self.base = base
        self.pageerrors = []
        self.fail_list = False
        self.prompt_requests = []
        self.max_prompts = None      # per-source cap handed to session_prompt_sources (default: the real one)
        self.hold = None             # session whose answer is kept back until release()
        self.held = []
        self.old_server = False      # a ComfyUI that was not restarted after the update: the route is missing

    def handle(self, route):
        req = route.request
        if not req.url.startswith(ORIGIN + "/"):
            return route.abort()
        path, _, query = req.url[len(ORIGIN):].partition("?")
        if path == "/builder.html":
            return route.fulfill(status=200, content_type="text/html; charset=utf-8", body=PAGE)
        if path.startswith("/conf_builder/") and path.endswith(".js"):
            fp = os.path.join(_MOD_DIR, os.path.basename(path))
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    return route.fulfill(status=200, content_type="application/javascript", body=f.read())
        if path == "/config_tester/list_sessions":
            if self.fail_list:
                return route.fulfill(status=500, content_type="application/json", body="[]")
            return route.fulfill(status=200, content_type="application/json", body=json.dumps(self.sessions()))
        if path == "/configbuilder/session_prompts" and self.old_server:
            return route.fulfill(status=404, content_type="text/plain", body="404: Not Found")   # aiohttp's own 404
        if path == "/configbuilder/session_prompts":
            raw = urllib.parse.parse_qs(query).get("session", [""])[0]
            self.prompt_requests.append(raw)
            status, payload = run_api.read_session_manifest(self.base, raw)
            if status == 200:
                kw = {"max_prompts": self.max_prompts} if self.max_prompts else {}
                payload = session_prompt_sources(payload, **kw)
                payload["session"] = raw
            answer = dict(status=status, content_type="application/json", body=json.dumps(payload))
            if raw == self.hold:
                self.held.append((route, answer))    # a slow server: answered later by release()
                return None
            return route.fulfill(**answer)
        return route.fulfill(status=404, body="")

    def release(self):
        for route, answer in self.held:
            route.fulfill(**answer)
        self.held = []

    def sessions(self):
        """What GET /config_tester/list_sessions answers: newest first, with the image count."""
        out = []
        for name in os.listdir(self.base):
            d = os.path.join(self.base, name)
            with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
                out.append({"name": name, "item_count": len(json.load(f)["items"]), "first_image": None,
                            "mtime": os.path.getmtime(d)})
        return sorted(out, key=lambda s: s["mtime"], reverse=True)

    # ----- page helpers
    def setup(self, **state):
        self.page.evaluate("s => window.__setup(s)", state)

    def open(self):
        self.page.locator("#cb-load-prompts-btn").click()
        expect(self.modal).to_be_visible()

    @property
    def modal(self):
        return self.page.locator(".cb-lp-modal")

    def runs(self):
        return self.page.locator("[data-cb-lp=runs] .cb-lp-run")

    def pick(self, name):
        self.runs().filter(has=self.page.locator(".cb-lp-run-name", has_text=name)).first.click()

    def rows(self):
        return self.page.locator("[data-cb-lp=prompts] .cb-lp-prompt")

    def row_texts(self):
        return self.rows().locator(".cb-lp-prompt-text").all_inner_texts()

    def sources(self):
        return self.page.locator("[data-cb-lp=sources] .cb-lp-source")

    def summary(self):
        return self.page.locator("[data-cb-lp=summary]")

    def load(self):
        self.page.locator("[data-cb-lp=load]").click()
        expect(self.modal).to_have_count(0)

    def state(self):
        return self.page.evaluate("({g: window.__node.state.global_positive_groups, n: window.__node.state.global_negative, "
                                  "saves: window.__node.saves, renders: window.__node.renders, "
                                  "session: window.__node.state.session_name, arrays: window.__node.state.config_arrays})")


@pytest.fixture
def lp(page, bench):
    h = Harness(page, bench)
    page.on("pageerror", lambda e: h.pageerrors.append(str(e)))
    page.route("**/*", h.handle)
    page.set_viewport_size({"width": 1300, "height": 900})
    page.goto(ORIGIN + "/builder.html")
    page.wait_for_function("window.__ready === true", timeout=15000)
    h.setup()
    yield h
    assert h.pageerrors == []


def test_button_opens_the_picker_and_lists_runs_newest_first(lp):
    btn = lp.page.locator("#cb-sec-prompts #cb-load-prompts-btn")
    expect(btn).to_be_visible()
    expect(btn).to_contain_text("Load prompts")
    lp.open()
    expect(lp.runs()).to_have_count(4)
    assert lp.runs().locator(".cb-lp-run-name").all_inner_texts() == ["run-global", "scan-old", "photos-no-prompts", "big-run"]
    expect(lp.runs().nth(0).locator(".cb-lp-run-meta")).to_contain_text("6 images")
    expect(lp.runs().nth(2).locator(".cb-lp-run-meta")).to_contain_text("1 image ")
    expect(lp.page.locator("[data-cb-lp=detail]")).to_contain_text("Pick a run on the left")
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_disabled()
    # the run filter narrows the list; every word must match
    lp.page.get_by_label("Filter runs").fill("RUN big")
    expect(lp.runs()).to_have_count(1)
    lp.page.get_by_label("Filter runs").fill("nothing-like-this")
    expect(lp.page.locator("[data-cb-lp=runs]")).to_contain_text("No run matches the filter")
    assert lp.prompt_requests == []          # nothing is read until a run is picked


def test_loading_a_run_replaces_only_the_global_prompts(lp):
    lp.setup(global_positive_groups=[["old prompt"]], global_negative="old negative")
    lp.open()
    lp.pick("run-global")
    expect(lp.sources()).to_have_count(3)
    assert lp.sources().locator(".cb-lp-source-title").all_inner_texts() == [
        "Global prompts", "Custom prompts", "Prompts found on the images"]
    expect(lp.sources().nth(0)).to_have_class("cb-lp-source active")
    expect(lp.sources().nth(0).locator(".cb-lp-source-detail")).to_have_text("4 prompts · used by configs 1, 2")
    expect(lp.sources().nth(1).locator(".cb-lp-source-detail")).to_have_text("2 prompts · config 3")
    assert lp.row_texts() == ["a cat, in space", "a cat, at sea", "a dog, in space", "a dog, at sea"]
    expect(lp.rows().nth(0).locator(".cb-lp-badges")).to_have_text("★ 1 · 2 img")
    expect(lp.rows().nth(2).locator(".cb-lp-badges")).to_have_text("")
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("4 of 4 selected")
    expect(lp.summary()).to_have_text("Replaces your 1 prompt with 4 prompts.")
    expect(lp.page.locator("[data-cb-lp=negative]")).to_be_checked()
    lp.load()
    st = lp.state()
    assert st["g"] == GLOBAL_GROUPS                      # the recorded group structure, not a flat list
    assert st["n"] == "blurry"
    assert (st["saves"], st["renders"]) == (1, 1)
    assert st["session"] == "my-new-run" and st["arrays"] == [{"name": "A"}]   # nothing else changed
    # the re-rendered section shows what was loaded
    expect(lp.page.locator("#cb-sec-prompts")).to_contain_text("4 combinations")
    assert lp.page.locator("#cb-sec-prompts textarea.cb-prompt-raw-editor").last.input_value() == "blurry"


def test_partial_selection_and_keeping_the_negative(lp):
    lp.setup(global_negative="keep me")
    lp.open()
    lp.pick("run-global")
    lp.rows().nth(1).locator("input").uncheck()
    lp.rows().nth(2).locator("input").uncheck()
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("2 of 4 selected")
    expect(lp.rows().nth(1)).not_to_have_class("cb-lp-prompt on")
    lp.page.locator("[data-cb-lp=negative]").uncheck()
    expect(lp.summary()).to_have_text("Loads 2 prompts.")
    lp.load()
    st = lp.state()
    assert st["g"] == [["a cat, in space", "a dog, at sea"]]
    assert st["n"] == "keep me"
    assert parse_prompt_input_nested(json.dumps(st["g"])) == ["a cat, in space", "a dog, at sea"]


def test_other_sources_of_the_same_run(lp):
    lp.open()
    lp.pick("run-global")
    lp.sources().nth(1).click()
    expect(lp.sources().nth(1)).to_have_class("cb-lp-source active")
    assert lp.row_texts() == ["custom one", "custom two"]
    expect(lp.rows().nth(0).locator(".cb-lp-badges")).to_have_text("1 img")
    expect(lp.page.locator(".cb-lp-neg-text")).to_have_text("custom neg")
    lp.sources().nth(2).click()
    # the images source lists what was actually generated, oldest first
    assert lp.row_texts() == ["a cat, at sea", "a cat, in space", "a dog, at sea", "custom one"]
    expect(lp.page.locator("[data-cb-lp=final-hint]")).to_have_count(0)   # configured prompts are on record
    # a selection belongs to its source: switching away and back starts from "everything" again
    lp.rows().nth(0).locator("input").uncheck()
    lp.page.get_by_label("Filter prompts").fill("cat")
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("3 of 4 selected")
    lp.sources().nth(0).click()
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("4 of 4 selected")
    lp.sources().nth(2).click()
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("4 of 4 selected")
    assert lp.page.get_by_label("Filter prompts").input_value() == ""
    expect(lp.rows()).to_have_count(4)
    lp.sources().nth(1).click()
    lp.load()
    st = lp.state()
    assert st["g"] == [["custom one", "custom two"]] and st["n"] == "custom neg"


def test_add_mode_with_the_favorited_shortcut(lp):
    lp.setup(global_positive_groups=[["mine", "misty forest path"]], global_negative="my negative")
    lp.open()
    lp.pick("scan-old")
    expect(lp.sources()).to_have_count(1)
    expect(lp.sources().nth(0).locator(".cb-lp-source-title")).to_have_text("Prompts found on the images")
    assert lp.row_texts() == ["misty forest path", "neon city street", "golden hour portrait"]
    expect(lp.rows().nth(0).locator(".cb-lp-badges")).to_have_text("★ 1 · 2 img")
    expect(lp.page.locator(".cb-lp-neg")).to_contain_text("the most used of 2")
    expect(lp.page.locator(".cb-lp-neg-text")).to_have_text("lowres")
    lp.page.get_by_label("Add to current prompts").check()
    expect(lp.page.locator("[data-cb-lp=negative]")).not_to_be_checked()   # adding keeps your negative by default
    expect(lp.summary()).to_have_text("Adds 2 prompts to your 2 (1 already there).")
    lp.page.locator("[data-cb-lp=favorited]").click()
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("1 of 3 selected")
    expect(lp.summary()).to_have_text("Adds 0 prompts to your 2 (1 already there).")
    lp.rows().nth(2).locator("input").check()
    expect(lp.summary()).to_have_text("Adds 1 prompt to your 2 (1 already there).")
    lp.load()
    st = lp.state()
    assert st["g"] == [["mine", "misty forest path", "golden hour portrait"]]
    assert st["n"] == "my negative"


def test_add_mode_says_when_current_groups_get_flattened(lp):
    lp.setup(global_positive_groups=[["a", "b"], ["1", "2"]])
    lp.open()
    lp.pick("scan-old")
    lp.page.get_by_label("Add to current prompts").check()
    expect(lp.summary()).to_have_text("Adds 3 prompts to your 4. Your current groups become one list.")
    lp.page.get_by_label("Replace current prompts").check()
    expect(lp.summary()).to_have_text("Replaces your 4 prompts with 3 prompts.")
    expect(lp.page.locator("[data-cb-lp=negative]")).to_be_checked()
    lp.page.get_by_label("Add to current prompts").check()
    lp.load()
    assert lp.state()["g"] == [["a, 1", "a, 2", "b, 1", "b, 2", "misty forest path", "neon city street", "golden hour portrait"]]


def test_nothing_selected_cannot_be_loaded(lp):
    lp.setup(global_positive_groups=[["keep"]])
    lp.open()
    lp.pick("scan-old")
    lp.page.get_by_role("button", name="None", exact=True).click()
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("0 of 3 selected")
    expect(lp.summary()).to_have_text("Select at least one prompt.")
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_disabled()
    lp.page.get_by_role("button", name="All", exact=True).click()
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_enabled()
    lp.page.keyboard.press("Escape")
    expect(lp.modal).to_have_count(0)
    st = lp.state()
    assert st["g"] == [["keep"]] and (st["saves"], st["renders"]) == (0, 0)   # closing changes nothing


def test_runs_without_prompts_and_runs_that_vanished(lp):
    lp.open()
    lp.pick("photos-no-prompts")
    expect(lp.page.locator("[data-cb-lp=detail]")).to_contain_text("No prompts are recorded in this run")
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_disabled()
    shutil.rmtree(os.path.join(lp.base, "scan-old"))     # deleted after the list was fetched
    lp.pick("scan-old")
    expect(lp.page.locator("[data-cb-lp=detail] .cb-lp-note.error")).to_contain_text("this run no longer exists")
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_disabled()
    lp.pick("run-global")                                 # and the picker recovers
    expect(lp.rows()).to_have_count(4)
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_enabled()


def test_long_lists_are_windowed_and_the_filter_reaches_everything(lp):
    lp.open()
    lp.pick("big-run")
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("700 of 700 selected")
    expect(lp.rows()).to_have_count(300)
    expect(lp.page.locator("[data-cb-lp=prompts]")).to_contain_text("400 more prompts match but are not drawn")
    lp.page.get_by_role("button", name="None", exact=True).click()
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("0 of 700 selected")
    lp.page.get_by_label("Filter prompts").fill("NUMBER 69")
    expect(lp.rows()).to_have_count(17)                     # x69 and 690..699: mostly beyond the first 300 rows
    lp.page.get_by_role("button", name="All", exact=True).click()
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("17 of 700 selected")
    lp.page.get_by_label("Filter prompts").fill("")
    lp.page.locator("[data-cb-lp=favorited]").click()        # 000, 100, ... 600
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("7 of 700 selected")
    lp.load()
    assert lp.state()["g"] == [[f"big prompt number {i:03d}" for i in range(0, 700, 100)]]


def test_picker_reopens_on_the_last_run_and_closes_on_backdrop_click(lp):
    lp.open()
    lp.pick("scan-old")
    expect(lp.rows()).to_have_count(3)
    lp.page.locator(".cb-lp-overlay").click(position={"x": 5, "y": 5})
    expect(lp.modal).to_have_count(0)
    lp.open()
    expect(lp.runs().filter(has_text="scan-old")).to_have_class("cb-lp-run active")
    expect(lp.rows()).to_have_count(3)
    assert lp.prompt_requests == ["scan-old", "scan-old"]
    assert lp.state()["saves"] == 0


def test_the_current_session_is_tagged_and_a_failing_list_is_reported(lp):
    lp.setup(session_name="scan-old")
    lp.open()
    expect(lp.runs().filter(has_text="scan-old").locator(".cb-lp-tag")).to_have_text("current")
    assert lp.page.locator(".cb-lp-tag").count() == 1
    lp.page.keyboard.press("Escape")
    lp.fail_list = True
    lp.open()
    expect(lp.page.locator("[data-cb-lp=runs] .cb-lp-note.error")).to_contain_text("Could not list the runs")


def test_typing_in_the_picker_does_not_reach_page_shortcuts(lp):
    lp.page.evaluate("window.__keys = []; document.addEventListener('keydown', e => window.__keys.push(e.key));")
    lp.open()
    lp.page.get_by_label("Filter runs").press_sequentially("ab")
    lp.page.keyboard.press("Delete")
    assert lp.page.evaluate("window.__keys") == []
    lp.page.keyboard.press("Escape")
    expect(lp.modal).to_have_count(0)
    assert lp.page.evaluate("window.__keys") == []          # Escape closed the picker and went no further
    lp.page.keyboard.press("Delete")
    assert lp.page.evaluate("window.__keys") == ["Delete"]  # listeners are released once it is closed


def test_a_slow_answer_for_an_earlier_click_never_replaces_the_run_on_screen(lp):
    lp.hold = "big-run"
    lp.open()
    lp.pick("big-run")
    expect(lp.page.locator("[data-cb-lp=detail]")).to_contain_text("Reading the prompts of")
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_disabled()
    lp.pick("run-global")                       # answered at once, while big-run is still pending
    expect(lp.rows()).to_have_count(4)
    assert len(lp.held) == 1
    lp.release()                                # the stale big-run answer finally arrives
    lp.page.wait_for_timeout(300)
    expect(lp.rows()).to_have_count(4)
    expect(lp.runs().filter(has_text="run-global")).to_have_class("cb-lp-run active")
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("4 of 4 selected")
    lp.load()
    assert lp.state()["g"] == GLOBAL_GROUPS


def test_a_truncated_group_structure_still_loads_whole(lp):
    lp.max_prompts = 3                          # the server lists 3 of the 4 combinations
    lp.setup(global_positive_groups=[["old"]])
    lp.open()
    lp.pick("run-global")
    expect(lp.rows()).to_have_count(3)
    expect(lp.page.locator("[data-cb-lp=prompts]")).to_contain_text(
        "Only the first 3 of 4 combinations are listed. Loading with everything selected keeps the whole group structure.")
    expect(lp.summary()).to_have_text("Replaces your 1 prompt with 4 prompts.")
    lp.page.get_by_label("Add to current prompts").check()
    expect(lp.summary()).to_have_text("Adds 3 prompts to your 1.")       # Add works on the listed rows only
    lp.page.get_by_label("Replace current prompts").check()
    lp.load()
    assert lp.state()["g"] == GLOBAL_GROUPS


def test_a_truncated_image_list_loads_exactly_the_listed_prompts(lp):
    lp.max_prompts = 50
    lp.open()
    lp.pick("big-run")
    expect(lp.rows()).to_have_count(50)
    expect(lp.page.locator("[data-cb-lp=selected-count]")).to_have_text("50 of 50 selected")
    expect(lp.page.locator("[data-cb-lp=prompts]")).to_contain_text("Only the first 50 of 700 prompts are listed.")
    expect(lp.sources().nth(0).locator(".cb-lp-source-detail")).to_contain_text("700 prompts")
    expect(lp.summary()).to_have_text("Loads 50 prompts.")
    lp.load()
    assert lp.state()["g"] == [[f"big prompt number {i:03d}" for i in range(50)]]


def test_final_prompts_of_scanned_images_are_flagged(lp):
    scan = [{"id": i, "positive": f"scanned prompt {i}, some_trigger", "negative": "", "favorited": False} for i in range(3)]
    _write(lp.base, "scan-a1111", {"session_name": "scan-a1111", "items": scan, "meta": {}}, T0 + 5000)
    lp.open()
    lp.pick("scan-a1111")
    expect(lp.page.locator("[data-cb-lp=final-hint]")).to_contain_text("These are the final prompts the images were made with")
    expect(lp.page.locator(".cb-lp-neg")).to_contain_text("no negative prompt")
    assert lp.page.locator("[data-cb-lp=negative]").count() == 0
    lp.load()
    assert lp.state()["g"] == [["scanned prompt 2, some_trigger", "scanned prompt 1, some_trigger", "scanned prompt 0, some_trigger"]]


def test_focus_stays_in_the_dialog_and_returns_to_the_button(lp):
    lp.page.locator("#cb-load-prompts-btn").focus()
    lp.page.keyboard.press("Enter")
    expect(lp.modal).to_be_visible()
    assert lp.page.evaluate("document.activeElement.getAttribute('aria-label')") == "Filter runs"
    lp.page.keyboard.press("Shift+Tab")         # backwards from the first stop wraps to the last one
    assert lp.page.evaluate("document.activeElement.closest('.cb-lp-modal') !== null")
    for _ in range(12):                         # and Tab never walks out into the page behind
        lp.page.keyboard.press("Tab")
        assert lp.page.evaluate("document.activeElement.closest('.cb-lp-modal') !== null")
    lp.page.keyboard.press("Escape")
    expect(lp.modal).to_have_count(0)
    assert lp.page.evaluate("document.activeElement.id") == "cb-load-prompts-btn"


def test_opening_twice_from_code_leaves_one_picker_and_no_stuck_escape_handler(lp):
    lp.page.evaluate("""async () => {
        const m = await import('/conf_builder/conf-builder-load-prompts.js');
        m.openLoadPromptsModal(window.__node);
        m.openLoadPromptsModal(window.__node);
        window.__keys = [];
        document.addEventListener('keydown', e => window.__keys.push(e.key));
    }""")
    expect(lp.page.locator(".cb-lp-overlay")).to_have_count(1)
    lp.page.locator(".cb-lp-x").click()         # closed by mouse: a leaked handler of the first picker would
    expect(lp.modal).to_have_count(0)           # still be waiting to swallow the next Escape
    lp.page.keyboard.press("Escape")
    assert lp.page.evaluate("window.__keys") == ["Escape"]


def test_a_server_that_was_not_restarted_after_the_update_says_so(lp):
    lp.old_server = True
    lp.open()
    lp.pick("run-global")
    note = lp.page.locator("[data-cb-lp=detail] .cb-lp-note.error")
    expect(note).to_contain_text("Restart ComfyUI to finish the update")
    expect(note).not_to_contain_text("no longer exists")
    expect(lp.page.locator("[data-cb-lp=load]")).to_be_disabled()
    lp.old_server = False                      # after the restart the same click works
    lp.pick("scan-old")
    expect(lp.rows()).to_have_count(3)

