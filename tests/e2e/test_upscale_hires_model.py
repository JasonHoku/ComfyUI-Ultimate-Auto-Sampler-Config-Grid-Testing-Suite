"""Dashboard upscale modal: the "HiRes model" override and its "From a previous run..." picker.

Fake origin, no ComfyUI. Builds on the UpscaleMock of test_upscale_modal.py and fakes the three extra
routes the section talks to: GET /config_tester/session_render_settings, GET /config_tester/list_sessions
(through Dashboard.sessions) and GET /object_info/LoraLoader; /configbuilder/model_lists is overridden with
checkpoint / VAE / sampler / scheduler lists.
"""
import json
import os
import re

import pytest

if os.environ.get("USCG_REQUIRE_E2E") == "1":
    import playwright.sync_api  # noqa: F401
else:
    pytest.importorskip("playwright.sync_api")

from playwright.sync_api import expect  # noqa: E402

import importlib.util  # noqa: E402

# tests/ has no packages (pytest imports by path), so load the sibling module the same way
_spec = importlib.util.spec_from_file_location("uscg_e2e_upscale_modal", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_upscale_modal.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
UpscaleMock, _fresh, _open, _preset, _step = _base.UpscaleMock, _base._fresh, _base._open, _base._preset, _base._step

pytestmark = pytest.mark.e2e

CKPT = "XL/damnIllustriousPony.safetensors"
CKPT2 = "SD15/realisticVision.safetensors"
VAE = "sdxl_vae.safetensors"
LORAS = ["a.safetensors", "b.safetensors"]
IMG = "/view?filename=smoke_0001.png&type=output&subfolder=benchmarks/smoke/images"

SETUP_OK = {"id": "s1", "model": CKPT, "model_type": "checkpoint", "lora": "a.safetensors:0.8:0.8", "vae": VAE,
            "sampler": "euler_ancestral", "scheduler": "normal", "steps": 30, "cfg": 5.0, "clip_skip": -2,
            "text_encoders": [], "clip_type": "stable_diffusion", "images": 12, "favorites": 4, "example_file": IMG}
SETUP_PLAIN = {"id": "s2", "model": CKPT2, "model_type": "checkpoint", "lora": "None", "vae": "Default",
               "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 20, "cfg": 7.0, "clip_skip": 0,
               "text_encoders": [], "clip_type": "stable_diffusion", "images": 3, "favorites": 0, "example_file": IMG}
SETUP_FLUX = {"id": "s3", "model": "flux/flux1-dev.safetensors", "model_type": "diffusion_model", "lora": "None",
              "vae": "Default", "sampler": "euler", "scheduler": "simple", "steps": 20, "cfg": 1.0, "clip_skip": None,
              "text_encoders": ["t5.safetensors"], "clip_type": "flux", "images": 5, "favorites": 1, "example_file": IMG}

SESSIONS = [  # newest first, like /config_tester/list_sessions
    {"name": "Other-run", "item_count": 40, "first_image": IMG, "mtime": 300},
    {"name": "smoke", "item_count": 24, "first_image": IMG, "mtime": 200},
    {"name": "Sexy-IL-mon2", "item_count": 312, "first_image": IMG, "mtime": 100},
]


class HiresMock(UpscaleMock):
    def __init__(self, d, presets=None):
        super().__init__(d, presets)
        d.sessions = [dict(s) for s in SESSIONS]
        self.settings = {
            "Sexy-IL-mon2": {"session": "Sexy-IL-mon2", "item_count": 312, "favorite_count": 40, "setups": [SETUP_OK, SETUP_PLAIN, SETUP_FLUX]},
            "smoke": {"session": "smoke", "item_count": 24, "favorite_count": 0, "setups": [SETUP_PLAIN]},
            "Other-run": {"session": "Other-run", "item_count": 40, "favorite_count": 2, "setups": [SETUP_FLUX]},
        }
        self.settings_requests = []     # session names asked for
        self.hold = {}                  # session name -> list of parked routes (answered by release())
        self.lora_requests = 0
        self.server_ready = True        # False = a ComfyUI that was not restarted after the update (route missing)
        d.routes["/configbuilder/model_lists"] = lambda r, q, b, qs: self._json(r, {
            "upscale_models": ["4x.safetensors"], "checkpoints": [CKPT, CKPT2], "vae": [VAE],
            "diffusion_models": ["minimax_h3_image_pruned_bf16.safetensors"],
            "samplers": ["euler", "euler_ancestral", "dpmpp_2m"], "schedulers": ["normal", "karras", "simple"]})
        d.routes["/config_tester/session_render_settings"] = self._settings
        d.routes["/object_info/LoraLoader"] = self._loras

    def _settings(self, route, req, body, query):
        from urllib.parse import parse_qs
        name = (parse_qs(query).get("session") or [""])[0]
        if not self.server_ready:
            return route.fulfill(status=404, content_type="text/plain", body="404: Not Found")   # aiohttp's own 404
        if name == "":
            return self._json(route, {"error": "missing or invalid session"}, 400)             # the modal's readiness probe
        self.settings_requests.append(name)
        if name in self.hold:
            self.hold[name].append(route)
            return None
        return self._answer(route, name)

    def _answer(self, route, name):
        if name not in self.settings:
            return self._json(route, {"error": "Session not found"}, 404)
        return self._json(route, self.settings[name])

    def release(self, name):
        for route in self.hold.pop(name, []):
            self._answer(route, name)

    def _loras(self, route, req, body, query):
        self.lora_requests += 1
        return self._json(route, {"LoraLoader": {"input": {"required": {"lora_name": [LORAS]}}}})


def _hm_toggle(d):
    return d.page.locator("#upscale-hires-model input[type=checkbox]")


def _hm_field(d, key):
    return d.page.locator(f'#upscale-hires-model [data-field="hires_model.{key}"]')


def _enable(d):
    _hm_toggle(d).check()
    expect(d.page.locator("#upscale-hires-model-body")).to_be_visible()


def _pick_from_run(d, run="Sexy-IL-mon2"):
    page = d.page
    page.locator("#upscale-hires-pick-btn").click()
    expect(page.locator("#upscale-hires-picker")).to_be_visible()
    page.locator(f'#hp-runs .hp-run[data-run="{run}"]').click()
    expect(page.locator("#hp-setups .hp-setup").first).to_be_visible()


def _hm(d):
    return d.page.evaluate("upscaleModalState.currentConfig.hires_model")


# ---- 1: the section --------------------------------------------------------------------------------------------
def test_enabling_shows_the_fields_and_a_blank_checkpoint_blocks_run(dashboard):
    d = dashboard
    m = HiresMock(d, [_preset("A", _step())])
    _fresh(d)
    _open(d)
    page = d.page
    expect(page.locator("#upscale-hires-model-body")).to_be_hidden()
    expect(page.locator("#upscale-start-btn")).to_be_enabled()
    assert m.lora_requests == 0                                   # LoRA names are fetched lazily

    _enable(d)
    for key in ("model", "lora", "lora_add", "vae", "sampler", "scheduler", "cfg", "clip_skip"):
        expect(_hm_field(d, key)).to_be_visible()
    expect(page.locator("#upscale-hires-pick-btn")).to_have_text("From a previous run…")
    expect(page.locator("#upscale-start-btn")).to_be_disabled()
    expect(page.locator("#upscale-validation .upm-err")).to_contain_text("Choose a checkpoint for the HiRes model")
    expect(_hm_field(d, "model")).to_have_class(re.compile("upm-invalid"))
    page.wait_for_function("upscaleModalState.loraNames !== null")
    assert m.lora_requests == 1

    # option lists: checkpoints from model_lists, "Image's own" blanks for sampler / scheduler, "Session default" VAE
    assert page.evaluate("[...document.querySelectorAll('#upscale-hires-model [data-field=\"hires_model.model\"] option')].map(o => o.value)") == ["", CKPT, CKPT2]
    assert page.evaluate("[...document.querySelectorAll('#upscale-hires-model [data-field=\"hires_model.sampler\"] option')].map(o => o.textContent)") == \
        ["Image's own", "euler", "euler_ancestral", "dpmpp_2m"]
    assert page.evaluate("document.querySelector('#upscale-hires-model [data-field=\"hires_model.vae\"] option').textContent") == "Session default"

    _hm_field(d, "model").select_option(CKPT)
    assert page.evaluate("document.querySelectorAll('#upscale-modal-content .upm-invalid').length") == 0
    expect(page.locator("#upscale-start-btn")).to_be_enabled()

    # a bad CFG / clip skip is marked and blocks Run; blank goes back to "image's own"
    cfg = _hm_field(d, "cfg")
    cfg.fill("150")
    cfg.dispatch_event("change")
    expect(cfg).to_have_class(re.compile("upm-invalid"))
    expect(page.locator("#upscale-validation .upm-err")).to_contain_text("HiRes CFG must be a number from 0 to 100")
    expect(page.locator("#upscale-start-btn")).to_be_disabled()
    cfg.fill("")
    cfg.dispatch_event("change")
    assert _hm(d)["cfg"] is None
    clip = _hm_field(d, "clip_skip")
    clip.fill("-2.5")
    clip.dispatch_event("change")
    expect(clip).to_have_class(re.compile("upm-invalid"))
    clip.fill("-2")
    clip.dispatch_event("change")
    expect(page.locator("#upscale-start-btn")).to_be_enabled()
    assert _hm(d)["clip_skip"] == -2

    # no HiRes step in the pipeline: a warning, not a block
    _card = page.locator('#upscale-modal-content [data-pipe="0"][data-step="0"]')
    _card.locator('select[data-field="mode"]').select_option("seedvr2")
    expect(page.locator("#upscale-validation .upm-warn")).to_contain_text("HiRes model is set but no step runs a HiRes pass")
    expect(page.locator("#upscale-start-btn")).to_be_enabled()


def test_add_lora_appends_to_the_stack(dashboard):
    d = dashboard
    HiresMock(d)
    _fresh(d)
    _open(d)
    page = d.page
    _enable(d)
    page.wait_for_function("upscaleModalState.loraNames !== null")
    add = _hm_field(d, "lora_add")
    assert page.evaluate("[...document.querySelectorAll('#upscale-hires-model [data-field=\"hires_model.lora_add\"] option')].map(o => o.value)") == [""] + LORAS
    add.select_option("b.safetensors")
    expect(_hm_field(d, "lora")).to_have_value("b.safetensors:1.0:1.0")     # replaces "None"
    assert _hm(d)["lora"] == "b.safetensors:1.0:1.0"
    expect(add).to_have_value("")
    _hm_field(d, "lora_add").select_option("a.safetensors")
    expect(_hm_field(d, "lora")).to_have_value("b.safetensors:1.0:1.0 + a.safetensors:1.0:1.0")
    # a typed stack is validated
    lora = _hm_field(d, "lora")
    lora.fill("a:x")
    lora.dispatch_event("change")
    expect(lora).to_have_class(re.compile("upm-invalid"))
    expect(d.page.locator("#upscale-validation .upm-err").filter(has_text="LoRA stack")).to_contain_text("LoRA stack must be name:model:clip entries joined with +")
    lora.fill("")
    lora.dispatch_event("change")
    assert _hm(d)["lora"] == "None"


# ---- 2: the picker -----------------------------------------------------------------------------------------------
def test_picker_lists_runs_and_setups_and_use_fills_everything(dashboard):
    d = dashboard
    m = HiresMock(d, [_preset("A", _step())])
    _fresh(d)
    _open(d)
    page = d.page
    _enable(d)
    page.locator("#upscale-hires-pick-btn").click()
    expect(page.locator("#upscale-hires-picker")).to_be_visible()

    # runs: the current session first and tagged, the rest in the server's (newest first) order
    runs = page.locator("#hp-runs .hp-run")
    expect(runs).to_have_count(3)
    assert page.evaluate("[...document.querySelectorAll('#hp-runs .hp-run')].map(r => r.dataset.run)") == ["smoke", "Other-run", "Sexy-IL-mon2"]
    expect(runs.first).to_contain_text("this session")
    expect(runs.first).to_contain_text("24 img")
    expect(page.locator("#hp-setups .hp-setup")).to_have_count(1)        # the current session's setups load on open
    assert m.settings_requests == ["smoke"]

    page.locator("#hp-filter").fill("sexy")
    expect(runs).to_have_count(1)
    runs.first.click()
    rows = page.locator("#hp-setups .hp-setup")
    expect(rows).to_have_count(3)
    first = rows.first
    expect(first).to_contain_text("damnIllustriousPony")
    expect(first).to_contain_text("LoRA: a:0.8")
    expect(first).to_contain_text("euler_ancestral · normal · 30 steps · cfg 5 · clip -2")
    expect(first).to_contain_text("★ 4 fav")
    expect(first).to_contain_text("12 img")
    assert page.evaluate("document.querySelector('#hp-setups .hp-setup img').getAttribute('src')") == IMG
    expect(page.locator("#hp-setups .hp-setup").nth(1).locator("[data-act=hp-use]")).to_be_enabled()

    # a diffusion-model setup is listed with its type and encoders and can be used too
    flux = rows.nth(2)
    expect(flux).to_contain_text("diffusion model")
    expect(flux).to_contain_text("TE: t5")
    expect(flux.locator("[data-act=hp-use]")).to_be_enabled()
    assert _hm(d)["model"] == ""

    first.locator("[data-act=hp-use]").click()
    expect(page.locator("#upscale-hires-picker")).to_have_count(0)
    expect(_hm_toggle(d)).to_be_checked()
    expect(_hm_field(d, "model")).to_have_value(CKPT)
    expect(_hm_field(d, "lora")).to_have_value("a.safetensors:0.8:0.8")
    expect(_hm_field(d, "vae")).to_have_value(VAE)
    expect(_hm_field(d, "sampler")).to_have_value("euler_ancestral")
    expect(_hm_field(d, "scheduler")).to_have_value("normal")
    expect(_hm_field(d, "cfg")).to_have_value("5")
    expect(_hm_field(d, "clip_skip")).to_have_value("-2")
    expect(page.locator("#upscale-hires-source")).to_have_text("Settings from: Sexy-IL-mon2 · damnIllustriousPony")
    expect(page.locator("#upscale-start-btn")).to_be_enabled()
    expect(page.locator("#upscale-preset-state")).to_have_text("Unsaved config")

    # Run posts exactly that
    page.locator("#upscale-start-btn").click()
    page.wait_for_function("upscaleModalState.jobId === 'upscale_t1'")
    assert len(m.start_bodies) == 1
    assert m.start_bodies[0]["upscale_config"]["hires_model"] == {
        "enabled": True, "model": CKPT, "model_type": "checkpoint", "text_encoders": [], "clip_type": "stable_diffusion", "gguf_options": None,
        "vae": VAE, "lora": "a.safetensors:0.8:0.8", "sampler": "euler_ancestral",
        "scheduler": "normal", "cfg": 5, "clip_skip": -2, "steps": 30, "source": "Sexy-IL-mon2 · damnIllustriousPony",
        "edit_prompt": ""}

    # typing over a field forgets the "from" line (it no longer describes the settings)... after the job ends
    m.status_seq = [{"status": "complete", "completed": 1, "total": 1, "outputs": 1, "current_step": "", "error": None}]
    expect(page.locator("#upscale-editor-fieldset")).to_have_js_property("disabled", False, timeout=10000)
    _hm_field(d, "sampler").select_option("euler")
    expect(page.locator("#upscale-hires-source")).to_be_hidden()
    assert _hm(d)["source"] == ""


def test_plain_setup_leaves_vae_on_session_default(dashboard):
    d = dashboard
    HiresMock(d)
    _fresh(d)
    _open(d)
    page = d.page
    _enable(d)
    page.locator("#upscale-hires-pick-btn").click()
    expect(page.locator("#hp-setups .hp-setup")).to_have_count(1)         # "this session" = smoke
    page.locator("#hp-setups .hp-setup [data-act=hp-use]").click()
    hm = _hm(d)
    assert hm["model"] == CKPT2 and hm["vae"] == "" and hm["lora"] == "None" and hm["clip_skip"] == 0 and hm["cfg"] == 7
    expect(_hm_field(d, "vae")).to_have_value("")
    expect(_hm_field(d, "clip_skip")).to_have_value("0")


def test_escape_and_backdrop_close_the_picker_without_touching_the_config(dashboard):
    d = dashboard
    HiresMock(d)
    _fresh(d)
    _open(d)
    page = d.page
    _enable(d)
    before = _hm(d)
    page.evaluate("window.__esc = 0; document.addEventListener('keydown', e => { if (e.key === 'Escape') window.__esc++; });")
    page.locator("#upscale-hires-pick-btn").click()
    expect(page.locator("#upscale-hires-picker")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#upscale-hires-picker-overlay")).to_have_count(0)
    assert page.evaluate("window.__esc") == 0                             # never reached the page's own hotkeys
    assert _hm(d) == before
    expect(page.locator("#upscale-modal-overlay")).to_be_visible()        # the upscale modal itself stays open

    page.locator("#upscale-hires-pick-btn").click()
    expect(page.locator("#upscale-hires-picker")).to_be_visible()
    page.locator("#upscale-hires-picker-overlay").click(position={"x": 4, "y": 4})
    expect(page.locator("#upscale-hires-picker-overlay")).to_have_count(0)
    page.locator("#upscale-hires-pick-btn").click()
    page.locator("#hp-close").click()
    expect(page.locator("#upscale-hires-picker-overlay")).to_have_count(0)
    assert _hm(d) == before
    # Escape with no picker open is left alone
    page.keyboard.press("Escape")
    assert page.evaluate("window.__esc") == 1


def test_a_slow_answer_for_an_older_run_does_not_replace_a_newer_one(dashboard):
    d = dashboard
    m = HiresMock(d)
    m.hold["Sexy-IL-mon2"] = []
    _fresh(d)
    _open(d)
    page = d.page
    _enable(d)
    page.locator("#upscale-hires-pick-btn").click()
    expect(page.locator("#hp-setups .hp-setup")).to_have_count(1)         # smoke
    page.locator('#hp-runs .hp-run[data-run="Sexy-IL-mon2"]').click()
    expect(page.locator("#hp-setups")).to_contain_text("Loading Sexy-IL-mon2")
    for _ in range(100):                                                   # the request is parked on the fake server
        if m.hold["Sexy-IL-mon2"]:
            break
        page.wait_for_timeout(50)
    page.locator('#hp-runs .hp-run[data-run="Other-run"]').click()
    expect(page.locator("#hp-setups .hp-setup")).to_have_count(1)
    expect(page.locator("#hp-setups")).to_contain_text("flux1-dev")
    m.release("Sexy-IL-mon2")                                              # the old answer arrives late
    page.wait_for_timeout(300)
    expect(page.locator("#hp-setups .hp-setup")).to_have_count(1)
    expect(page.locator("#hp-setups")).to_contain_text("flux1-dev")
    expect(page.locator("#hp-setups")).not_to_contain_text("damnIllustriousPony")


def test_picker_shows_a_failed_run(dashboard):
    d = dashboard
    m = HiresMock(d)
    del m.settings["smoke"]                                                # the current session 404s
    _fresh(d)
    _open(d)
    _enable(d)
    d.page.locator("#upscale-hires-pick-btn").click()
    expect(d.page.locator("#hp-setups")).to_contain_text("Could not read this run: Session not found")
    d.page.locator('#hp-runs .hp-run[data-run="Other-run"]').click()
    expect(d.page.locator("#hp-setups .hp-setup")).to_have_count(1)


# ---- 3: presets ---------------------------------------------------------------------------------------------------
def test_preset_round_trip_keeps_hires_model(dashboard):
    d = dashboard
    m = HiresMock(d, [_preset("A", _step())])
    _fresh(d)
    _open(d)
    page = d.page
    page.select_option("#upscale-preset-select", label="A")
    expect(page.locator("#upscale-preset-state")).to_have_text("Preset: A")
    assert _hm(d)["enabled"] is False                                      # an old preset (no hires_model) loads disabled
    _enable(d)
    expect(page.locator("#upscale-preset-state")).to_have_text("Preset: A (modified)")
    _pick_from_run(d)
    page.locator("#hp-setups .hp-setup").first.locator("[data-act=hp-use]").click()
    page.locator("#upscale-preset-update").click()
    page.wait_for_function("upscaleModalState.loadedPresetSnapshot && upscaleModalState.loadedPresetSnapshot.hires_model.enabled === true")
    saved = m.presets[0]["hires_model"]
    assert saved["enabled"] is True and saved["model"] == CKPT and saved["lora"] == "a.safetensors:0.8:0.8"
    assert saved["sampler"] == "euler_ancestral" and saved["cfg"] == 5 and saved["clip_skip"] == -2 and saved["vae"] == VAE
    expect(page.locator("#upscale-preset-state")).to_have_text("Preset: A")

    # reload the page-level state: the preset brings every field back
    _fresh(d)
    page.locator("#upscale-modal-overlay").evaluate("el => el.style.display = 'none'")
    _open(d)
    page.select_option("#upscale-preset-select", label="A")
    expect(_hm_toggle(d)).to_be_checked()
    expect(_hm_field(d, "model")).to_have_value(CKPT)
    expect(_hm_field(d, "lora")).to_have_value("a.safetensors:0.8:0.8")
    expect(_hm_field(d, "cfg")).to_have_value("5")
    expect(page.locator("#upscale-hires-source")).to_contain_text("Sexy-IL-mon2")

    # editing any field makes the preset "modified"; Revert brings the saved values back
    _hm_field(d, "cfg").fill("6.5")
    _hm_field(d, "cfg").dispatch_event("change")
    expect(page.locator("#upscale-preset-state")).to_have_text("Preset: A (modified)")
    page.locator("#upscale-preset-revert").click()
    expect(page.locator("#upscale-preset-state")).to_have_text("Preset: A")
    expect(_hm_field(d, "cfg")).to_have_value("5")


# ---- 4: phone ---------------------------------------------------------------------------------------------------
def test_phone_picker_fits_and_buttons_are_touchable(phone_dashboard):
    d = phone_dashboard()
    HiresMock(d)
    _fresh(d)
    _open(d)
    page = d.page
    page.locator("#upscale-hires-model input[type=checkbox]").check()
    page.locator("#upscale-hires-pick-btn").tap()
    expect(page.locator("#upscale-hires-picker")).to_be_visible()
    page.locator('#hp-runs .hp-run[data-run="Sexy-IL-mon2"]').tap()
    expect(page.locator("#hp-setups .hp-setup").first).to_be_visible()
    m = page.evaluate("""() => { const p = document.getElementById('upscale-hires-picker');
        const btns = [...p.querySelectorAll('button')].filter(b => b.offsetParent !== null && !b.disabled);
        const r = p.getBoundingClientRect();
        return { w: r.width, iw: window.innerWidth, sw: p.scrollWidth, cw: p.clientWidth, bodySw: document.documentElement.scrollWidth,
                 small: btns.filter(b => { const q = b.getBoundingClientRect(); return q.width < 43.5 || q.height < 43.5; }).map(b => b.id || b.textContent) }; }""")
    assert m["w"] <= m["iw"] + 1 and m["sw"] <= m["cw"] + 1 and m["bodySw"] <= m["iw"] + 1, m
    assert m["small"] == [], m
    page.locator("#hp-setups .hp-setup").first.locator("[data-act=hp-use]").tap()
    expect(page.locator("#upscale-hires-picker")).to_have_count(0)
    assert json.loads(json.dumps(d.page.evaluate("upscaleModalState.currentConfig.hires_model.model"))) == CKPT


def test_a_server_that_was_not_restarted_keeps_the_override_off(dashboard):
    """Old Python would ignore hires_model and upscale with the session model: the section must not be usable."""
    d = dashboard
    m = HiresMock(d, presets=[])
    m.server_ready = False
    _fresh(d)
    d.page.evaluate("localStorage.setItem('uscg_upscale_modal_cfg', JSON.stringify({config: %s, loadedPresetName: null}))" % json.dumps(
        {"pipelines": [{"active": True, "name": "P", "steps": [{"mode": "hires_only"}]}],
         "hires_model": {"enabled": True, "model": CKPT, "lora": "None"}}))
    _open(d)
    note = d.page.locator("#upscale-hires-not-ready")
    expect(note).to_contain_text("restart ComfyUI")
    assert d.page.locator("#upscale-hires-model input[type=checkbox]").count() == 0
    assert d.page.locator("#upscale-hires-pick-btn").count() == 0
    assert _hm(d)["enabled"] is False          # a stored config with it on is switched off, nothing else changes
    assert _hm(d)["model"] == CKPT
    d.page.locator("#upscale-start-btn").click()
    expect(d.page.locator("#upscale-start-btn")).to_be_disabled()
    assert m.start_bodies and m.start_bodies[-1]["upscale_config"]["hires_model"]["enabled"] is False


def test_use_on_a_diffusion_setup_fills_type_encoders_and_steps_and_needs_a_vae(dashboard):
    d = dashboard
    HiresMock(d, presets=[])
    _fresh(d)
    _open(d)
    _pick_from_run(d, "Other-run")
    d.page.locator("#hp-setups .hp-setup").first.locator("[data-act=hp-use]").click()
    hm = _hm(d)
    assert hm["model_type"] == "diffusion_model" and hm["text_encoders"] == ["t5.safetensors"] and hm["clip_type"] == "flux"
    assert hm["steps"] == 20 and hm["model"] == "flux/flux1-dev.safetensors"
    expect(_hm_field(d, "model_type")).to_have_value("diffusion_model")
    expect(_hm_field(d, "text_encoders")).to_have_value("t5.safetensors")
    expect(_hm_field(d, "steps")).to_have_value("20")
    # the setup's VAE was "Default": a diffusion model has none bundled, so Run is blocked until one is picked
    expect(_hm_field(d, "vae")).to_have_class(re.compile(r"upm-invalid"))
    expect(d.page.locator("#upscale-start-btn")).to_be_disabled()
    _hm_field(d, "vae").select_option(VAE)
    expect(_hm_field(d, "vae")).not_to_have_class(re.compile(r"upm-invalid"))
    expect(d.page.locator("#upscale-start-btn")).to_be_enabled()


def test_h3_image_type_fills_its_defaults_and_shows_the_edit_prompt(dashboard):
    d = dashboard
    HiresMock(d, presets=[])
    _fresh(d)
    _open(d)
    _enable(d)
    expect(_hm_field(d, "edit_prompt")).to_have_count(0)
    _hm_field(d, "model_type").select_option("minimax_h3_image")
    hm = _hm(d)
    assert hm["model_type"] == "minimax_h3_image" and hm["clip_type"] == "minimax"
    assert (hm["sampler"], hm["scheduler"], hm["cfg"], hm["steps"]) == ("euler", "simple", 1, 6)
    assert "<Picture 1>" in hm["edit_prompt"]
    ta = _hm_field(d, "edit_prompt")
    expect(ta).to_be_visible()
    ta.fill("make <Picture 1> sharper")
    ta.dispatch_event("change")
    assert _hm(d)["edit_prompt"] == "make <Picture 1> sharper"


def test_h3_model_as_plain_diffusion_model_offers_the_reference_edit_switch(dashboard):
    # "From a previous run" on a text-to-image H3 run copies model_type diffusion_model: that only denoises
    d = dashboard
    HiresMock(d, presets=[])
    _fresh(d)
    _open(d)
    _enable(d)
    _hm_field(d, "model_type").select_option("diffusion_model")
    sw = d.page.locator("#upscale-hires-h3-switch")
    expect(sw).to_have_count(0)
    _hm_field(d, "model").select_option("minimax_h3_image_pruned_bf16.safetensors")
    _hm_field(d, "lora").fill("minimax/hp.safetensors:1.0")
    _hm_field(d, "lora").dispatch_event("change")
    expect(sw).to_be_visible()
    sw.click()
    hm = _hm(d)
    assert hm["model_type"] == "minimax_h3_image" and hm["model"] == "minimax_h3_image_pruned_bf16.safetensors"
    assert hm["lora"] == "minimax/hp.safetensors:1.0" and hm["clip_type"] == "minimax" and hm["steps"] == 6
    expect(_hm_field(d, "edit_prompt")).to_be_visible()
    expect(sw).to_have_count(0)

