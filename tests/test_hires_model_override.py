"""Dashboard Upscale "HiRes model" override (server half): validation twin rules, the pure runner helpers,
the real _run_upscale_thread / _upscale_one_item driven with fakes, and config_utils.session_render_settings."""
import json
import os
import sys
import threading
import time
import types

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from tests.upscale_runner_loader import load_runner  # noqa: E402
from config_utils import session_render_settings  # noqa: E402

ur = load_runner()
_PKG = os.path.basename(_ROOT)


def _cfg(hires_model=None, steps=None):
    cfg = {"pipelines": [{"steps": steps if steps is not None else [{"mode": "hires_only"}]}]}
    if hires_model is not None:
        cfg["hires_model"] = hires_model
    return cfg


def _hm(**kw):
    base = {"enabled": True, "model": "other.safetensors", "vae": "", "lora": "None", "sampler": "",
            "scheduler": "", "cfg": None, "clip_skip": None, "source": ""}
    base.update(kw)
    return base


def _fields(cfg):
    errors, warnings = ur._validate_upscale(cfg)
    return [e["field"] for e in errors], [w["field"] for w in warnings], errors, warnings


# --------------------------------------------------------------------------- validation twin
def test_legacy_configs_without_hires_model_are_fine():
    for hm in (None, "nope", [], 3):
        cfg = _cfg()
        if hm is not None:
            cfg["hires_model"] = hm
        errs, warns, _, _ = _fields(cfg)
        assert errs == [] and warns == []


def test_enabled_with_blank_model_is_an_error():
    for model in ("", "   ", None):
        errs, _, errors, _ = _fields(_cfg(_hm(model=model)))
        assert errs == ["hires_model.model"]
        assert errors[0]["path"] == "" and errors[0]["msg"] == "Choose a checkpoint for the HiRes model"
    assert _fields(_cfg(_hm(enabled=False, model="")))[0] == []


def test_valid_override_has_no_errors_or_warnings():
    errs, warns, _, _ = _fields(_cfg(_hm(cfg=7.5, clip_skip=-2, sampler="euler", scheduler="karras",
                                         lora="a.safetensors:0.8:0.6 + b.safetensors")))
    assert errs == [] and warns == []


def test_switched_off_values_are_ignored():
    """A stray value in an old preset must not block a run whose HiRes model section is hidden."""
    errs, warns, _, _ = _fields(_cfg(_hm(enabled=False, model="", cfg="abc", clip_skip=99, lora="a:1:1:1"),
                                     steps=[{"mode": "model_only", "upscale_models": ["4x.pth"]}]))
    assert errs == [] and warns == []
    errs, _, _, _ = _fields(_cfg(_hm(enabled=True, model="m", cfg="abc", clip_skip=99, lora="a:1:1:1")))
    assert errs == ["hires_model.cfg", "hires_model.clip_skip", "hires_model.lora"]


@pytest.mark.parametrize("value,ok", [(None, True), ("", True), (0, True), (100, True), ("7.5", True),
                                      (-1, False), (100.5, False), ("abc", False), (True, False), ([], False)])
def test_cfg_rule(value, ok):
    errs, _, errors, _ = _fields(_cfg(_hm(cfg=value)))
    assert (errs == []) == ok
    if not ok:
        assert errs == ["hires_model.cfg"] and errors[0]["msg"] == "HiRes CFG must be a number from 0 to 100"


@pytest.mark.parametrize("value,ok", [(None, True), ("", True), (0, True), (-24, True), (24, True), ("-2", True),
                                      (25, False), (-25, False), (1.5, False), ("x", False), (True, False)])
def test_clip_skip_rule(value, ok):
    errs, _, errors, _ = _fields(_cfg(_hm(clip_skip=value)))
    assert (errs == []) == ok
    if not ok:
        assert errs == ["hires_model.clip_skip"]
        assert errors[0]["msg"] == "HiRes clip skip must be a whole number from -24 to 24"


@pytest.mark.parametrize("stack,ok", [
    ("None", True), ("", True), (None, True),
    ("a.safetensors", True), ("a.safetensors:0.8", True), ("a.safetensors:0.8:0.6", True),
    ("XL/a.safetensors:1:1 + b.safetensors:0.5", True), ("a:1:1+b:1:1", True),
    ("a.safetensors:x", False), ("a.safetensors:1:y", False), ("a:1:1:1", False), ("a:1:1 + ", False),
    (":1:1", False), ("a + + b", False), (5, False),
])
def test_lora_stack_rule(stack, ok):
    errs, _, errors, _ = _fields(_cfg(_hm(lora=stack)))
    assert (errs == []) == ok
    if not ok:
        assert errs == ["hires_model.lora"]
        assert errors[0]["msg"] == "LoRA stack must be name:model:clip entries joined with +"


def test_warning_when_no_active_step_runs_a_hires_pass():
    msg = "HiRes model is set but no step runs a HiRes pass"
    for steps in ([{"mode": "model_only", "upscale_models": ["x.pth"]}], [{"mode": "seedvr2"}],
                  [{"mode": "hires_only", "active": False}, {"mode": "model_only", "upscale_models": ["x.pth"]}]):
        errs, warns, _, warnings = _fields(_cfg(_hm(), steps=steps))
        assert "hires_model.enabled" in warns and msg in [w["msg"] for w in warnings]
    # an inactive pipeline does not count either
    cfg = {"pipelines": [{"active": False, "steps": [{"mode": "hires_only"}]},
                         {"steps": [{"mode": "model_only", "upscale_models": ["x.pth"]}]}], "hires_model": _hm()}
    assert "hires_model.enabled" in _fields(cfg)[1]
    # every hires mode silences it; disabled never warns
    for mode, extra in (("hires_only", {}), ("model_then_hires", {"upscale_models": ["x.pth"]}),
                        ("florence2_hires", {"florence2": {"text_input": "face"}})):
        assert "hires_model.enabled" not in _fields(_cfg(_hm(), steps=[{"mode": mode, **extra}]))[1]
    assert _fields(_cfg(_hm(enabled=False), steps=[{"mode": "seedvr2"}]))[1] == []


def test_route_string_form_reports_the_error():
    msgs = ur.validate_upscale_config(_cfg(_hm(model="")))
    assert msgs == ["Choose a checkpoint for the HiRes model"]


# --------------------------------------------------------------------------- pure helpers
def test_hires_override_disabled_or_blank_is_none():
    assert ur._hires_override({}) is None
    assert ur._hires_override({"hires_model": "x"}) is None
    assert ur._hires_override({"hires_model": _hm(enabled=False)}) is None
    assert ur._hires_override({"hires_model": _hm(model="  ")}) is None
    assert ur._hires_override(None) is None


def test_hires_override_normalizes():
    o = ur._hires_override({"hires_model": _hm(model=" m.safetensors ", vae="Default", lora="",
                                               sampler=" euler ", cfg="6.5", clip_skip="-2")})
    assert o == {"model": "m.safetensors", "vae": "", "lora": "None", "sampler": "euler", "scheduler": "",
                 "cfg": 6.5, "clip_skip": -2, "model_type": "checkpoint", "text_encoders": [], "clip_type": "",
                 "gguf_options": None, "steps": None, "reference_edit": False, "edit_prompt": ""}
    o = ur._hires_override({"hires_model": _hm(vae="x.vae", lora="a:1:1+b:0.5:0.5", cfg="", clip_skip=None)})
    assert o["vae"] == "x.vae" and o["lora"] == "a:1:1 + b:0.5:0.5" and o["cfg"] is None and o["clip_skip"] is None
    assert ur._hires_override({"hires_model": _hm(clip_skip=0)})["clip_skip"] == 0   # 0 = "none", still an override


def test_effective_item_replaces_only_what_is_set_and_never_the_seed():
    item = {"id": 1, "seed": 99, "sampler": "euler", "scheduler": "normal", "cfg": 5.0, "clip_skip": -2, "steps": 30}
    o = {"model": "m", "vae": "", "lora": "None", "sampler": "dpmpp_2m", "scheduler": "", "cfg": None,
         "clip_skip": 0}
    eff = ur._effective_item(item, o)
    assert eff is not item
    assert eff == {**item, "sampler": "dpmpp_2m", "clip_skip": 0}
    assert item["sampler"] == "euler" and item["clip_skip"] == -2          # the source is untouched
    assert ur._effective_item(item, None) == item and ur._effective_item(item, None) is not item
    full = ur._effective_item(item, {**o, "scheduler": "karras", "cfg": 7.0})
    assert (full["scheduler"], full["cfg"], full["seed"]) == ("karras", 7.0, 99)


def test_tag_hires_output_keys():
    o = {"model": "m.safetensors", "vae": "", "lora": "None", "sampler": "", "scheduler": "", "cfg": None,
         "clip_skip": None}
    assert ur._tag_hires_output({}, o) == {"upscale_hires_model": "m.safetensors"}
    full = {"model": "m.safetensors", "vae": "v.vae", "lora": "a:1:1", "sampler": "euler", "scheduler": "karras",
            "cfg": 6.0, "clip_skip": -2}
    assert ur._tag_hires_output({"x": 1}, full) == {
        "x": 1, "upscale_hires_model": "m.safetensors", "upscale_hires_lora": "a:1:1", "upscale_hires_vae": "v.vae",
        "upscale_hires_sampler": "euler", "upscale_hires_scheduler": "karras", "upscale_hires_cfg": 6.0,
        "upscale_hires_clip_skip": -2}
    # stale tags are dropped; with no override it only cleans
    assert ur._tag_hires_output({"upscale_hires_model": "old", "upscale_hires_cfg": 1, "keep": 2}, None) == {"keep": 2}
    assert ur._tag_hires_output({"upscale_hires_lora": "old"}, o) == {"upscale_hires_model": "m.safetensors"}


# --------------------------------------------------------------------------- the runner, driven with fakes
class _Patcher:
    def __init__(self, name):
        self.name = name
        self.model_options = {}

    def clone(self):
        c = _Patcher(self.name)
        c.model_options = dict(self.model_options)
        return c

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn


class _Vae:
    def __init__(self, tag):
        self.tag = tag

    def encode(self, t):
        return "latent"


class _Arr:
    def unsqueeze(self, _n):
        return self

    def __getitem__(self, _k):
        return self


class _Rig:
    """Everything the runner touches, faked; records what it was called with."""

    def __init__(self, monkeypatch, tmp_path, existing=("src.safetensors", "other.safetensors")):
        from PIL import Image
        self.mp, self.tmp = monkeypatch, tmp_path
        self.images = tmp_path / "images"
        self.images.mkdir()
        Image.new("RGB", (64, 64), (10, 20, 30)).save(str(self.images / "a.png"))
        self.ckpt_calls, self.vae_calls, self.lora_calls = [], [], []
        self.encode_calls, self.upscale_calls, self.f2_calls = [], [], []
        self.existing = {"checkpoints": set(existing), "loras": {"a.safetensors", "b.safetensors"}, "vae": {"v.vae"}}
        self.saved = []

        import folder_paths
        monkeypatch.setattr(folder_paths, "get_full_path",
                            lambda folder, name: "x" if name in self.existing.get(folder, ()) else None, raising=False)
        monkeypatch.setattr(ur, "_clean_vram", lambda: None)
        monkeypatch.setattr(ur, "save_manifest", lambda path, data: None)
        monkeypatch.setattr(ur, "_save_and_stamp", lambda *a, **k: self.saved.append(a[1]))
        monkeypatch.setattr(ur.torch, "from_numpy", lambda a: _Arr(), raising=False)
        monkeypatch.setattr(ur, "load_checkpoint", self._load_checkpoint)
        monkeypatch.setattr(ur, "load_vae_by_name", lambda name: self.vae_calls.append(name) or _Vae("explicit"))
        monkeypatch.setattr(ur, "encode_pair_cached", self._encode_pair)
        monkeypatch.setattr(ur, "upscale_image", self._upscale)
        lu = sys.modules[f"{_PKG}.lora_utils"]
        monkeypatch.setattr(lu, "load_loras_to_model", self._load_loras, raising=False)
        monkeypatch.setattr(lu, "LoRAFileNotFoundError", _LoraMissing, raising=False)
        self.lora_raises = None

    def _load_checkpoint(self, **kw):
        self.ckpt_calls.append(kw["target_model_name"])
        return _Patcher(kw["target_model_name"]), f"clip:{kw['target_model_name']}", _Vae("ckpt")

    def _load_loras(self, model, clip, defs):
        self.lora_calls.append(list(defs))
        if self.lora_raises:
            raise _LoraMissing(self.lora_raises)
        return model, clip + "+lora", {}

    def _encode_pair(self, clip, cache, pos, neg, clip_skip):
        self.encode_calls.append((clip, clip_skip))
        return "POS", "NEG"

    def _upscale(self, latent, vae, model, step_config, config, pos, neg, w, h):
        from PIL import Image
        self.upscale_calls.append({"config": dict(config), "vae": vae.tag, "model": model.name})
        return Image.new("RGB", (96, 96)), 0.25

    def run(self, upscale_config, items=None, meta=None):
        items = items if items is not None else [_item()]
        manifest = {"items": list(items), "meta": meta if meta is not None else {"model": "src.safetensors"}}
        job = {"id": "upscale_t", "session_name": "s", "status": "running", "completed": 0, "total": len(items),
               "outputs": 0, "current_image": "", "current_step": "", "error": None,
               "cancel": threading.Event(), "started_at": time.time(), "finished_at": None}
        ur._run_upscale_thread(job, list(items), upscale_config, manifest["meta"], manifest,
                               str(self.tmp / "m.json"), str(self.images), "s")
        return job, manifest


class _LoraMissing(Exception):
    def __init__(self, name, message=None):
        self.lora_name = name
        super().__init__(message or name)


def _item(**kw):
    base = {"id": 1, "filename": "a.png", "model": "src.safetensors", "sampler": "euler", "scheduler": "normal",
            "cfg": 5.0, "clip_skip": -2, "seed": 777, "steps": 30, "positive": "p", "negative": "n",
            "width": 64, "height": 64, "lora": "None", "lora_expanded": "None", "vae": "Default"}
    base.update(kw)
    return base


_STEPS = [{"mode": "hires_only", "upscale_ratios": "1.5", "hires_denoise": "0.3"}]


@pytest.fixture
def rig(monkeypatch, tmp_path):
    return _Rig(monkeypatch, tmp_path)


def test_override_loads_the_override_checkpoint_not_the_session_model(rig):
    job, manifest = rig.run(_cfg(_hm(model="other.safetensors"), steps=_STEPS))
    assert job["status"] == "complete", job["error"]
    assert rig.ckpt_calls == ["other.safetensors"]                 # never meta.model
    assert rig.upscale_calls[0]["model"] == "other.safetensors"
    assert rig.lora_calls == [] and rig.vae_calls == []


def test_override_does_not_need_the_session_model_to_exist(monkeypatch, tmp_path):
    rig = _Rig(monkeypatch, tmp_path, existing=("other.safetensors",))
    job, _ = rig.run(_cfg(_hm(model="other.safetensors"), steps=_STEPS))
    assert job["status"] == "complete", job["error"]


def test_override_lora_stack_is_applied_with_parsed_definitions(rig):
    job, _ = rig.run(_cfg(_hm(lora="a.safetensors:0.8:0.6 + b.safetensors"), steps=_STEPS))
    assert job["status"] == "complete", job["error"]
    assert rig.lora_calls == [[("a.safetensors", 0.8, 0.6), ("b.safetensors", 1.0, 1.0)]]
    assert rig.encode_calls[0][0] == "clip:other.safetensors+lora"     # prompts encoded with the LoRA-patched CLIP


def test_override_explicit_vae_is_loaded_and_used(rig):
    job, _ = rig.run(_cfg(_hm(vae="v.vae"), steps=_STEPS))
    assert job["status"] == "complete", job["error"]
    assert rig.vae_calls == ["v.vae"] and rig.upscale_calls[0]["vae"] == "explicit"


def test_override_default_vae_keeps_session_vae_handling(rig):
    job, _ = rig.run(_cfg(_hm(vae="Default"), steps=_STEPS), meta={"model": "src.safetensors", "vae": "v.vae"})
    assert job["status"] == "complete", job["error"]
    assert rig.vae_calls == ["v.vae"]                               # meta.vae, as the session would


def test_upscale_image_gets_overridden_settings_but_the_items_seed(rig):
    job, _ = rig.run(_cfg(_hm(sampler="dpmpp_2m", scheduler="karras", cfg=7.5, clip_skip=-1), steps=_STEPS))
    assert job["status"] == "complete", job["error"]
    seen = rig.upscale_calls[0]["config"]
    assert (seen["sampler"], seen["scheduler"], seen["cfg"], seen["clip_skip"]) == ("dpmpp_2m", "karras", 7.5, -1)
    assert seen["seed"] == 777 and seen["steps"] == 30
    assert rig.encode_calls[0][1] == -1                              # the effective clip_skip encodes the prompts


def test_unset_override_fields_keep_the_images_own_values(rig):
    rig.run(_cfg(_hm(), steps=_STEPS))
    seen = rig.upscale_calls[0]["config"]
    assert (seen["sampler"], seen["scheduler"], seen["cfg"], seen["clip_skip"]) == ("euler", "normal", 5.0, -2)
    assert rig.encode_calls[0][1] == -2


def test_outputs_carry_hires_tags_and_keep_the_source_model(rig):
    job, manifest = rig.run(_cfg(_hm(lora="a.safetensors:1:1", vae="v.vae", sampler="dpmpp_2m", cfg=6, clip_skip=-1),
                                 steps=_STEPS))
    assert job["status"] == "complete", job["error"]
    out = manifest["items"][0]
    assert out["upscaled"] is True and out["model"] == "src.safetensors"      # the dashboard groups by this
    assert out["upscale_hires_model"] == "other.safetensors"
    assert out["upscale_hires_lora"] == "a.safetensors:1:1" and out["upscale_hires_vae"] == "v.vae"
    assert out["upscale_hires_sampler"] == "dpmpp_2m" and out["upscale_hires_cfg"] == 6.0
    assert out["upscale_hires_clip_skip"] == -1
    assert "upscale_hires_scheduler" not in out
    assert out["sampler"] == "euler" and out["seed"] == 777                    # the entry still describes the source


def test_minimal_override_only_tags_the_model(rig):
    _, manifest = rig.run(_cfg(_hm(), steps=_STEPS))
    tags = {k: v for k, v in manifest["items"][0].items() if k.startswith("upscale_hires_")}
    assert tags == {"upscale_hires_model": "other.safetensors"}


def test_disabled_override_changes_nothing(rig):
    for hires_model in (None, _hm(enabled=False)):
        rig.ckpt_calls.clear(); rig.upscale_calls.clear()
        job, manifest = rig.run(_cfg(hires_model, steps=_STEPS))
        assert job["status"] == "complete", job["error"]
        assert rig.ckpt_calls == ["src.safetensors"] and rig.lora_calls == []
        assert rig.upscale_calls[0]["config"]["sampler"] == "euler"
        assert not [k for k in manifest["items"][0] if k.startswith("upscale_hires_")]


def test_stale_hires_tags_on_the_source_are_not_inherited(rig):
    src = _item(upscale_hires_model="old.safetensors", upscale_hires_cfg=9.0, upscale_hires_lora="x:1:1")
    for hires_model in (None, _hm(model="other.safetensors")):
        _, manifest = rig.run(_cfg(hires_model, steps=_STEPS), items=[dict(src)])
        out = manifest["items"][0]
        tags = {k for k in out if k.startswith("upscale_hires_")}
        assert tags == ({"upscale_hires_model"} if hires_model else set())
        if hires_model:
            assert out["upscale_hires_model"] == "other.safetensors"


def test_model_only_steps_are_not_tagged(rig):
    steps = [{"mode": "model_only", "upscale_models": ["x.pth"], "upscale_size": "2"}]
    _, manifest = rig.run(_cfg(_hm(), steps=steps))
    assert manifest["items"][0]["upscaled"] is True
    assert not [k for k in manifest["items"][0] if k.startswith("upscale_hires_")]


def test_missing_override_checkpoint_is_a_job_error_naming_it(rig):
    job, manifest = rig.run(_cfg(_hm(model="gone.safetensors"), steps=_STEPS))
    assert job["status"] == "error" and "gone.safetensors" in job["error"] and job["finished_at"]
    assert rig.ckpt_calls == [] and len(manifest["items"]) == 1


def test_missing_override_vae_is_a_job_error_naming_it(rig):
    job, _ = rig.run(_cfg(_hm(vae="nope.vae"), steps=_STEPS))
    assert job["status"] == "error" and "nope.vae" in job["error"] and rig.ckpt_calls == []


def test_missing_lora_file_is_a_job_error_naming_it(rig):
    job, _ = rig.run(_cfg(_hm(lora="a.safetensors:1:1 + ghost.safetensors:1:1"), steps=_STEPS))
    assert job["status"] == "error" and "ghost.safetensors" in job["error"] and job["finished_at"]
    assert rig.ckpt_calls == [] and rig.lora_calls == []             # caught before loading anything


def test_lora_loader_raising_lora_not_found_is_a_job_error_naming_it(rig):
    rig.lora_raises = "a.safetensors"
    job, _ = rig.run(_cfg(_hm(lora="a.safetensors:1:1"), steps=_STEPS))
    assert job["status"] == "error" and "a.safetensors" in job["error"] and job["finished_at"]


def test_missing_session_checkpoint_still_errors_without_an_override(monkeypatch, tmp_path):
    rig = _Rig(monkeypatch, tmp_path, existing=("other.safetensors",))
    job, _ = rig.run(_cfg(None, steps=_STEPS))
    assert job["status"] == "error" and "src.safetensors" in job["error"]


def test_florence2_uses_the_override_model_without_stacking_the_source_lora(rig):
    florence = pytest.importorskip(f"{_PKG}.florence2_hires")
    from PIL import Image

    def fake_step(**kw):
        rig.f2_calls.append(kw)
        return {"status": "ok", "image_pil": Image.new("RGB", (80, 80)), "image_width": 80, "image_height": 80,
                "duration": 0.1}

    rig.mp.setattr(florence, "run_florence2_step", fake_step)
    rig.mp.setattr(florence, "preflight_florence2", lambda: None)
    steps = [{"mode": "florence2_hires", "hires_denoise": "0.4", "florence2": {"text_input": "face"}}]
    src = _item(lora="src_lora:1:1", lora_expanded="src_lora:1:1")
    job, manifest = rig.run(_cfg(_hm(lora="a.safetensors:1:1", sampler="dpmpp_2m", cfg=6, clip_skip=-1), steps=steps),
                            items=[src])
    assert job["status"] == "complete", job["error"]
    call = rig.f2_calls[0]
    assert call["session_model_name"] == "other.safetensors" and call["item"]["model"] == "other.safetensors"
    assert call["item"]["lora"] == "None" and call["item"]["lora_expanded"] == "None"   # override stack already on the handles
    assert call["item"]["seed"] == 777 and call["clip_skip"] == -1
    assert call["fallback_handles"][0].name == "other.safetensors"
    out = manifest["items"][0]
    assert out["model"] == "src.safetensors" and out["lora"] == "src_lora:1:1"          # entry still describes the source
    assert out["upscale_hires_model"] == "other.safetensors" and out["upscale_hires_clip_skip"] == -1
    assert out["upscale_hires_lora"] == "a.safetensors:1:1"
    assert "upscale_hires_cfg" not in out and "upscale_hires_sampler" not in out         # Florence2 uses the step's own


def test_florence2_without_override_is_unchanged(rig):
    florence = pytest.importorskip(f"{_PKG}.florence2_hires")
    from PIL import Image

    def fake_step(**kw):
        rig.f2_calls.append(kw)
        return {"status": "ok", "image_pil": Image.new("RGB", (80, 80)), "image_width": 80, "image_height": 80}

    rig.mp.setattr(florence, "run_florence2_step", fake_step)
    rig.mp.setattr(florence, "preflight_florence2", lambda: None)
    steps = [{"mode": "florence2_hires", "hires_denoise": "0.4", "florence2": {"text_input": "face"}}]
    job, manifest = rig.run(_cfg(None, steps=steps), items=[_item(lora="src_lora:1:1")])
    assert job["status"] == "complete", job["error"]
    call = rig.f2_calls[0]
    assert call["session_model_name"] == "src.safetensors" and call["item"]["lora"] == "src_lora:1:1"
    assert not [k for k in manifest["items"][0] if k.startswith("upscale_hires_")]


# --------------------------------------------------------------------------- session_render_settings
def _r(**kw):
    base = {"model": "m1.safetensors", "model_type": "checkpoint", "lora": "None", "vae": "Default",
            "sampler": "euler", "scheduler": "normal", "steps": 30, "cfg": 5.0, "clip_skip": -2,
            "file": "/view?filename=x.webp"}
    base.update(kw)
    return base


def test_render_settings_groups_counts_and_orders():
    items = [  # newest first, like a real manifest
        _r(file="/new", favorited=True),
        _r(sampler="dpmpp_2m", file="/b1"), _r(sampler="dpmpp_2m", file="/b2"), _r(sampler="dpmpp_2m", file="/b3"),
        _r(file="/old", favorited=True), _r(file="/oldest"),
    ]
    out = session_render_settings({"items": items})
    assert out["item_count"] == 6 and out["favorite_count"] == 2
    assert [s["id"] for s in out["setups"]] == ["s1", "s2"]
    first, second = out["setups"]
    assert (first["sampler"], first["images"], first["favorites"]) == ("euler", 3, 2)    # favorites beat image count
    assert (second["sampler"], second["images"], second["favorites"]) == ("dpmpp_2m", 3, 0)
    assert first["example_file"] == "/old"          # the OLDEST favorited image of the group
    assert second["example_file"] == "/b3"          # no favorites: the oldest image
    assert out["truncated"] is False and out["total"] == 2
    json.dumps(out)


def test_render_settings_group_key_fields():
    base = _r()
    variants = [dict(base), _r(model="m2"), _r(lora="a:1:1"), _r(vae="x.vae"), _r(sampler="heun"),
                _r(scheduler="karras"), _r(steps=20), _r(cfg=6.0), _r(clip_skip=-1), _r(model_type="diffusion")]
    out = session_render_settings({"items": variants + [dict(base)]})
    assert len(out["setups"]) == len(variants)
    assert out["setups"][0]["images"] == 2          # the duplicate joined the first group


def test_render_settings_uses_lora_expanded_and_defaults():
    item = _r(lora="XL/*:0.8", lora_expanded="XL/a:0.8:0.8 + XL/b:0.8:0.8")
    del item["vae"], item["model_type"]
    s = session_render_settings({"items": [item, _r(lora="XL/*:0.8", lora_expanded="XL/a:0.8:0.8 + XL/b:0.8:0.8")]})
    assert len(s["setups"]) == 1
    setup = s["setups"][0]
    assert setup["lora"] == "XL/a:0.8:0.8 + XL/b:0.8:0.8"
    # missing vae / model_type group with their defaults
    s = session_render_settings({"items": [item, _r(lora_expanded=item["lora_expanded"])]})
    assert len(s["setups"]) == 1 and s["setups"][0]["vae"] == "Default" and s["setups"][0]["model_type"] == "checkpoint"
    s = session_render_settings({"items": [_r(lora=None, lora_expanded=None)]})
    assert s["setups"][0]["lora"] == "None"


def test_render_settings_skips_upscaled_preview_modelless_and_garbage():
    items = [_r(upscaled=True), _r(preview=True), _r(model=""), _r(model=None), {"id": 3}, "junk", None, 5, [],
             _r(favorited=True)]
    out = session_render_settings({"items": items})
    assert len(out["setups"]) == 1 and out["setups"][0]["images"] == 1
    assert out["favorite_count"] == 1


def test_render_settings_text_encoders_and_clip_type_from_the_first_image():
    items = [_r(text_encoders=["new"], clip_type="newtype"),
             _r(text_encoders=["t5.safetensors", "clip_l.safetensors"], clip_type="flux")]   # oldest = last
    setup = session_render_settings({"items": items})["setups"][0]
    assert setup["text_encoders"] == ["t5.safetensors", "clip_l.safetensors"] and setup["clip_type"] == "flux"
    plain = session_render_settings({"items": [_r()]})["setups"][0]
    assert plain["text_encoders"] == [] and plain["clip_type"] == ""


def test_render_settings_casts_numbers_when_they_parse():
    setup = session_render_settings({"items": [_r(cfg="5.5", steps="30", clip_skip="-2")]})["setups"][0]
    assert setup["cfg"] == 5.5 and setup["steps"] == 30 and setup["clip_skip"] == -2
    assert isinstance(setup["cfg"], float) and isinstance(setup["steps"], int)
    odd = session_render_settings({"items": [_r(cfg="auto", steps="many", clip_skip=None)]})["setups"][0]
    assert (odd["cfg"], odd["steps"], odd["clip_skip"]) == ("auto", "many", None)
    # "5" and 5.0 are the same setup
    assert len(session_render_settings({"items": [_r(cfg=5), _r(cfg="5.0")]})["setups"]) == 1


def test_render_settings_ties_keep_first_seen_order():
    items = [_r(model="newest"), _r(model="middle"), _r(model="oldest")]       # manifest order: newest first
    assert [s["model"] for s in session_render_settings({"items": items})["setups"]] == ["oldest", "middle", "newest"]


def test_render_settings_cap_and_truncated():
    items = [_r(model=f"m{i}") for i in range(7)]
    out = session_render_settings({"items": items}, max_setups=3)
    assert len(out["setups"]) == 3 and out["truncated"] is True and out["total"] == 7
    assert [s["id"] for s in out["setups"]] == ["s1", "s2", "s3"]
    assert len(session_render_settings({"items": [_r(model=f"m{i}") for i in range(250)]})["setups"]) == 200


def test_render_settings_example_file_without_file_key():
    out = session_render_settings({"items": [_r(file=None, favorited=True), _r(file="/second")]})
    assert out["setups"][0]["example_file"] == "/second"
    assert session_render_settings({"items": [{"model": "m"}]})["setups"][0]["example_file"] is None


@pytest.mark.parametrize("garbage", [None, 5, "x", [], {}, {"items": None}, {"items": "no"}, {"items": [None, 1]},
                                     {"meta": "x"}, [{"model": "m"}], [_r(), "x"]])
def test_render_settings_never_raises(garbage):
    out = session_render_settings(garbage)
    assert isinstance(out["setups"], list) and out["item_count"] >= 0
    json.dumps(out)


def test_render_settings_bare_list_manifest():
    out = session_render_settings([_r(favorited=True), _r()])
    assert out["item_count"] == 2 and out["setups"][0]["images"] == 2 and out["setups"][0]["favorites"] == 1


def test_render_settings_unhashable_garbage_values_do_not_raise():
    out = session_render_settings({"items": [_r(sampler=["a"], steps={"x": 1}, cfg=[1], clip_skip={}),
                                             _r(vae=["v"], lora=["l"])]})
    assert len(out["setups"]) == 2
    json.dumps(out)


# --------------------------------------------------------------------------- diffusion / GGUF models

def _dm(**kw):
    base = _hm(model="MOSS/x.safetensors", model_type="diffusion_model", text_encoders=["qwen.safetensors"],
               clip_type="moss_image", vae="flux2-vae.safetensors", steps=10)
    base.update(kw)
    return base


def test_diffusion_override_needs_text_encoders_and_a_vae():
    assert _fields(_cfg(_dm()))[0] == []
    assert _fields(_cfg(_dm(text_encoders=[])))[0] == ["hires_model.text_encoders"]
    assert _fields(_cfg(_dm(text_encoders=["", "  "])))[0] == ["hires_model.text_encoders"]
    assert _fields(_cfg(_dm(vae="Default")))[0] == ["hires_model.vae"]
    assert _fields(_cfg(_dm(vae="")))[0] == ["hires_model.vae"]
    assert _fields(_cfg(_dm(model_type="llm")))[0] == ["hires_model.model_type"]
    assert _fields(_cfg(_dm(steps=0)))[0] == ["hires_model.steps"]
    assert _fields(_cfg(_dm(steps=151)))[0] == ["hires_model.steps"]
    assert _fields(_cfg(_hm(steps=None)))[0] == []        # a checkpoint needs neither encoders nor a VAE


def test_diffusion_override_is_normalized():
    o = ur._hires_override({"hires_model": _dm(text_encoders=[" qwen.safetensors ", "", 3], steps="12")})
    assert o["model_type"] == "diffusion_model" and o["text_encoders"] == ["qwen.safetensors"]
    assert o["clip_type"] == "moss_image" and o["gguf_options"] is None and o["steps"] == 12
    assert ur._effective_item(_item(), o)["steps"] == 12
    tagged = ur._tag_hires_output({}, o)
    assert tagged["upscale_hires_model_type"] == "diffusion_model" and tagged["upscale_hires_text_encoders"] == ["qwen.safetensors"]
    assert tagged["upscale_hires_steps"] == 12
    assert "upscale_hires_model_type" not in ur._tag_hires_output({}, ur._hires_override({"hires_model": _hm()}))


def test_diffusion_override_loads_through_the_diffusion_loader_with_the_named_vae(monkeypatch, tmp_path):
    rig = _Rig(monkeypatch, tmp_path)
    rig.existing["diffusion_models"] = {"MOSS/x.safetensors"}
    rig.existing["text_encoders"] = {"qwen.safetensors"}
    rig.existing["vae"].add("flux2-vae.safetensors")
    calls = []

    def fake_diffusion(**kw):
        calls.append(kw)
        return _Patcher(kw["model_name"]), f"clip:{kw['model_name']}", None
    monkeypatch.setattr(ur, "load_diffusion_model_and_clip", fake_diffusion)
    job, manifest = rig.run(_cfg(_dm(), steps=[{"mode": "hires_only", "upscale_ratios": "1.5", "hires_denoise": "0.3", "hires_steps": 0}]))
    assert job["status"] == "complete", job["error"]
    assert rig.ckpt_calls == []                                   # never the checkpoint loader
    assert calls[0]["model_name"] == "MOSS/x.safetensors" and calls[0]["model_type"] == "diffusion_model"
    assert calls[0]["text_encoder_paths"] == ["qwen.safetensors"] and calls[0]["clip_type_str"] == "moss_image"
    assert rig.vae_calls == ["flux2-vae.safetensors"] and rig.upscale_calls[0]["vae"] == "explicit"
    assert rig.upscale_calls[0]["config"]["steps"] == 10          # the override's steps reach the sampler
    assert manifest["items"][0]["upscale_hires_model_type"] == "diffusion_model"


def test_diffusion_override_with_a_missing_model_or_encoder_is_a_job_error(monkeypatch, tmp_path):
    rig = _Rig(monkeypatch, tmp_path)
    rig.existing["vae"].add("flux2-vae.safetensors")
    job, _ = rig.run(_cfg(_dm(), steps=_STEPS))
    assert job["status"] == "error" and "MOSS/x.safetensors" in job["error"]
    rig.existing["diffusion_models"] = {"MOSS/x.safetensors"}
    job, _ = rig.run(_cfg(_dm(), steps=_STEPS))
    assert job["status"] == "error" and "qwen.safetensors" in job["error"]


# --------------------------------------------------------------------------- MiniMax H3 Image reference edit

def _h3(**kw):
    base = _hm(model="minimax_h3_image_pruned_bf16.safetensors", model_type="minimax_h3_image",
               text_encoders=["minimax/qwen3vl.safetensors"], clip_type="", vae="h3vae.safetensors",
               sampler="euler", scheduler="simple", cfg=1, steps=6,
               edit_prompt="sharpen <Picture 1>, keep the pose. {prompt}")
    base.update(kw)
    return base


def test_h3_edit_needs_a_prompt_encoders_a_vae_and_hires_only_steps():
    assert _fields(_cfg(_h3()))[0] == []
    assert _fields(_cfg(_h3(edit_prompt="  ")))[0] == ["hires_model.edit_prompt"]
    assert _fields(_cfg(_h3(text_encoders=[])))[0] == ["hires_model.text_encoders"]
    assert _fields(_cfg(_h3(vae="Default")))[0] == ["hires_model.vae"]
    seedvr = {"mode": "seedvr2", "seedvr2": {"dit_model": "d.safetensors"}}
    assert _fields(_cfg(_h3(), steps=[{"mode": "hires_only"}, seedvr]))[0] == []
    errs = _fields(_cfg(_h3(), steps=[{"mode": "hires_only"}, {"mode": "model_then_hires", "upscale_models": ["4x.pth"]}]))[2]
    assert [(e["path"], e["field"]) for e in errs] == [("p0.s1", "mode")]
    # switched off, or another model type: no edit rules
    assert _fields(_cfg(_h3(enabled=False, edit_prompt="")))[0] == []
    assert _fields(_cfg(_dm(edit_prompt=""), steps=[{"mode": "model_then_hires", "upscale_models": ["4x.pth"]}]))[0] == []


def test_h3_edit_override_is_normalized_and_tagged():
    o = ur._hires_override({"hires_model": _h3()})
    assert o["reference_edit"] is True and o["model_type"] == "minimax_h3_image"
    assert o["edit_prompt"] == "sharpen <Picture 1>, keep the pose. {prompt}"
    tagged = ur._tag_hires_output({}, o)
    assert tagged["upscale_hires_model_type"] == "minimax_h3_image"
    assert tagged["upscale_hires_edit_prompt"] == o["edit_prompt"]
    assert ur._hires_override({"hires_model": _dm()})["reference_edit"] is False
    assert "upscale_hires_edit_prompt" not in ur._tag_hires_output({}, ur._hires_override({"hires_model": _dm(edit_prompt="x")}))


def test_reference_canvas_and_prompt_helpers():
    assert ur._reference_canvas(832, 1216, 2) == (1664, 2432)          # about 4 MP
    assert ur._reference_canvas(832, 1216, 1.5) == (1248, 1824)
    assert ur._reference_canvas(10, 10, 1) == (32, 32)
    o = ur._hires_override({"hires_model": _h3()})
    assert ur._edit_prompt_for(o, {"positive": "a cat"}) == "sharpen <Picture 1>, keep the pose. a cat"
    assert ur._edit_prompt_for(o, {}) == "sharpen <Picture 1>, keep the pose. "


def _h3_rig(monkeypatch, tmp_path):
    rig = _Rig(monkeypatch, tmp_path)
    rig.existing["diffusion_models"] = {"minimax_h3_image_pruned_bf16.safetensors"}
    rig.existing["text_encoders"] = {"minimax/qwen3vl.safetensors"}
    rig.existing["vae"].add("h3vae.safetensors")
    rig.load_calls, rig.edit_calls = [], []

    def fake_diffusion(**kw):
        rig.load_calls.append(kw)
        return _Patcher(kw["model_name"]), "h3clip", None
    monkeypatch.setattr(ur, "load_diffusion_model_and_clip", fake_diffusion)

    def fake_edit(model, clip, vae, ref_pil, prompt, width, height, seed, steps, cfg, sampler, scheduler):
        from PIL import Image
        rig.edit_calls.append({"ref": ref_pil.size, "prompt": prompt, "size": (width, height), "seed": seed,
                               "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler,
                               "clip": clip, "vae": vae.tag, "model": model.name})
        return Image.new("RGB", (width, height)), 0.5
    monkeypatch.setattr(ur, "_h3_reference_edit", fake_edit)
    return rig


def test_h3_edit_job_loads_the_diffusion_model_and_edits_from_the_picture(monkeypatch, tmp_path):
    rig = _h3_rig(monkeypatch, tmp_path)
    job, manifest = rig.run(_cfg(_h3(), steps=[{"mode": "hires_only", "upscale_ratios": "2", "hires_denoise": "0.3, 0.5"}]))
    assert job["status"] == "complete", job["error"]
    assert rig.ckpt_calls == [] and rig.upscale_calls == []
    assert rig.encode_calls == []                                   # no session prompt encode
    call = rig.load_calls[0]
    assert call["model_type"] == "diffusion_model" and call["clip_type_str"] == "minimax"
    assert call["text_encoder_paths"] == ["minimax/qwen3vl.safetensors"]
    assert rig.vae_calls == ["h3vae.safetensors"]
    assert len(rig.edit_calls) == 1                                 # several denoise values: an edit runs once
    e = rig.edit_calls[0]
    assert e["ref"] == (64, 64) and e["size"] == (128, 128)
    assert e["prompt"] == "sharpen <Picture 1>, keep the pose. p"
    assert (e["seed"], e["steps"], e["cfg"], e["sampler"], e["scheduler"]) == (777, 6, 1.0, "euler", "simple")
    assert e["vae"] == "explicit" and e["clip"] == "h3clip"
    out = manifest["items"][0]
    assert out["upscaled"] and (out["width"], out["height"]) == (128, 128) and out["upscale_denoise"] == 1.0
    assert out["upscale_hires_model_type"] == "minimax_h3_image" and out["upscale_hires_edit_prompt"]


def test_h3_edit_chained_steps_edit_the_previous_result_and_step_steps_win(monkeypatch, tmp_path):
    rig = _h3_rig(monkeypatch, tmp_path)
    steps = [{"mode": "hires_only", "upscale_ratios": "2", "hires_steps": 0},
             {"mode": "hires_only", "upscale_ratios": "1.5", "hires_steps": 9}]
    job, manifest = rig.run(_cfg(_h3(), steps=steps))
    assert job["status"] == "complete", job["error"]
    assert [c["ref"] for c in rig.edit_calls] == [(64, 64), (128, 128)]
    assert [c["size"] for c in rig.edit_calls] == [(128, 128), (192, 192)]
    assert [c["steps"] for c in rig.edit_calls] == [6, 9]
    assert len([i for i in manifest["items"] if i.get("upscaled")]) == 1

