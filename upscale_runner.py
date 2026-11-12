"""
Dashboard Upscale Runner
Background thread for upscaling images triggered from the dashboard.
Loads models via ComfyUI APIs, runs upscale pipeline chains,
saves results and updates manifests.

Cancellation (Roadmap 93): a job carries a threading.Event. It is checked at every
granularity the runner controls (per image, per pipeline, per expanded step, per combo,
before the SeedVR2 / Florence2 calls) and INSIDE sampling through a cloned model whose
unet-function wrapper raises UpscaleCancelled once the event is set. The process-wide
comfy.model_management interrupt flag is deliberately NOT used: it would also kill a
Generator run in the main queue and a leftover True would abort the next queued prompt.
SeedVR2 runs as an external node call, so it can only be cancelled between steps.
"""

import math
import os
import re
import time
import json
import threading
import uuid

import torch
import numpy as np
from PIL import Image as PILImage

from .model_loader import load_checkpoint, load_vae_by_name, load_diffusion_model_and_clip
from .batch_encoding import encode_prompt_with_combinators, encode_pair_cached
from .regional_prompt import append_to_base
from .image_generation import upscale_image, decode_latent_with_vae, create_image_metadata
from .manifest_utils import save_manifest, base_dims_of
from . import image_metrics
from . import comfy_nodes_workflow

import comfy.model_management as mm

# Active upscale jobs (module-level state)
_upscale_jobs = {}
_jobs_lock = threading.RLock()

ALREADY_RUNNING_MSG = "An upscale job is already running for this session"
_ACTIVE_STATES = ("running", "cancelling")
_VALID_MODES = ("hires_only", "model_only", "model_then_hires", "seedvr2", "florence2_hires")
_HIRES_MODES = ("hires_only", "model_then_hires", "florence2_hires")   # modes with a HiRes sampling pass
_HIRES_MODEL_TYPES = ("checkpoint", "diffusion_model", "gguf", "minimax_h3_image")   # what a HiRes model override can load
# Reference-edit models: the HiRes pass does not re-noise the image's latent, it builds a new picture from the
# image (shown to the model as <Picture 1>) and an edit prompt, sampled from an empty latent at denoise 1.
_REFERENCE_EDIT_TYPES = ("minimax_h3_image",)
_REFERENCE_EDIT_MODES = ("hires_only", "seedvr2")    # step modes that can run with a reference-edit model
_H3_CANVAS_MULTIPLE = 32


class UpscaleCancelled(Exception):
    """Raised inside the upscale thread when the user cancels the job."""


def _check_cancel(job):
    ev = job.get("cancel")
    if ev is not None and ev.is_set():
        raise UpscaleCancelled()


# =============================================================================
# CONFIG VALIDATION (pure-Python mirror of resources/logic_upscale_edit.js)
# =============================================================================
_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _num(v):
    """Strict number: int/float or a plain decimal string; anything else (including 'x', '', None) -> None."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str):
        s = v.strip()
        return float(s) if _NUM_RE.match(s) else None
    return None


def _num_list(v):
    """('1.5, 2' -> ([1.5, 2.0], bad)) ; empty entries are skipped like the runner does."""
    parts = [p.strip() for p in str(v).split(",")]
    parts = [p for p in parts if p]
    vals, bad = [], False
    for p in parts:
        n = _num(p)
        if n is None:
            bad = True
        else:
            vals.append(n)
    return parts, vals, bad


def _is_int(n):
    return n is not None and n == int(n)


def _falsy(v):
    return v is None or v is False or v == 0 or v == ""


def _validate_upscale(cfg):
    """-> (errors, warnings); each entry {"path", "field", "msg"}. Same rules as validateUpscaleConfig()."""
    errors, warnings = [], []

    def err(path, field, msg):
        errors.append({"path": path, "field": field, "msg": msg})

    def warn(path, field, msg):
        warnings.append({"path": path, "field": field, "msg": msg})

    if not isinstance(cfg, dict) or not isinstance(cfg.get("pipelines"), list):
        err("", "pipelines", "Config has no pipelines")
        return errors, warnings

    any_active = False
    for pi, pipe in enumerate(cfg["pipelines"]):
        if not isinstance(pipe, dict) or pipe.get("active", True) is False:
            continue
        steps = pipe.get("steps")
        steps = steps if isinstance(steps, list) else []
        for si, step in enumerate(steps):
            if not isinstance(step, dict) or step.get("active", True) is False:
                continue
            any_active = True
            path = f"p{pi}.s{si}"
            mode = step.get("mode") or "hires_only"
            if mode not in _VALID_MODES:
                err(path, "mode", f"Unknown mode '{mode}'")
                continue
            hires = mode in ("hires_only", "model_then_hires")
            f2 = mode == "florence2_hires"
            model = mode in ("model_only", "model_then_hires")

            rep = step.get("repeat")
            if _falsy(rep):
                rep = 1
            else:
                rn = _num(rep)
                if rn is not None and rn < 1:
                    rep = 1
            rn = _num(rep)
            if not _is_int(rn) or rn < 1 or rn > 20:
                err(path, "repeat", "Repeat must be a whole number from 1 to 20")

            if hires:
                ratios = step.get("upscale_ratios")
                ratios = "1.5" if _falsy(ratios) else ratios
                parts, vals, bad = _num_list(ratios)
                if not parts:
                    err(path, "upscale_ratios", "Enter at least one ratio, e.g. 1.5, 2")
                elif bad:
                    err(path, "upscale_ratios", "Ratios must be numbers separated by commas")
                elif any(v <= 0 or v > 8 for v in vals):
                    err(path, "upscale_ratios", "Each ratio must be above 0 and at most 8")
            if hires or f2:
                dn = step.get("hires_denoise")
                dn = "0.3" if _falsy(dn) else dn
                parts, vals, bad = _num_list(dn)
                if not parts:
                    err(path, "hires_denoise", "Enter at least one denoise value, e.g. 0.3")
                elif bad:
                    err(path, "hires_denoise", "Denoise must be numbers separated by commas")
                elif any(v < 0 or v > 1 for v in vals):
                    err(path, "hires_denoise", "Each denoise value must be between 0 and 1")
                elif f2 and len(vals) > 1:
                    warn(path, "hires_denoise", "Florence2 uses only the first denoise value")
                hs = step.get("hires_steps", 0) if "hires_steps" in step else 0
                hn = _num(hs)
                if not _is_int(hn) or hn < 0 or hn > 150:
                    err(path, "hires_steps", "HiRes steps must be a whole number from 0 to 150")
            if hires and step.get("hires_tiled_sampling"):
                for key, label in (("hires_tile_width", "Tile width"), ("hires_tile_height", "Tile height")):
                    v = step.get(key)
                    v = 512 if _falsy(v) else v
                    n = _num(v)
                    if n is None or n < 64 or n % 8 != 0:
                        err(path, key, f"{label} must be a multiple of 8 and at least 64")
            if hires and step.get("tiled_vae"):
                v = step.get("tile_size")
                v = 512 if _falsy(v) else v
                n = _num(v)
                if n is None or n < 128:
                    err(path, "tile_size", "VAE tile size must be at least 128")
            if model:
                models = step.get("upscale_models")
                if not isinstance(models, list) or len([m for m in models if m]) == 0:
                    err(path, "upscale_models", "Select at least one upscale model")
            if mode == "model_only":
                v = step.get("upscale_size")
                v = "2.0" if _falsy(v) else v
                n = _num(v)
                if n is None or n <= 0:
                    err(path, "upscale_size", "Size multiplier must be a number above 0")
            if mode == "seedvr2":
                sv = step.get("seedvr2")
                if sv is not None and not isinstance(sv, dict):
                    sv = {}
                if sv is not None:
                    if not str(sv.get("dit_model") or "").strip():
                        err(path, "dit_model", "Choose a SeedVR2 DiT model")
                    if sv.get("resolution") is not None:
                        n = _num(sv.get("resolution"))
                        if n is None or n < 16:
                            err(path, "resolution", "SeedVR2 resolution must be at least 16")
            if f2:
                fl = step.get("florence2")
                if fl is not None and not isinstance(fl, dict):
                    fl = {}
                if fl is not None and not str(fl.get("text_input") or "").strip():
                    err(path, "text_input", "Say what Florence2 should detect (e.g. face)")

    if not any_active:
        err("", "pipelines", "Turn on at least one pipeline that has an active step")
    if cfg.get("hires_prompt_adjust") and not str(cfg.get("hires_prompt_text") or "").strip():
        warn("", "hires_prompt_text", "Prompt adjustment is on but the HiRes prompt is empty")

    # HiRes model override (job level). Missing / not a dict = disabled (old presets), never an error.
    # Switched off, its values do not matter: a stray number in an old preset must not block a run whose
    # HiRes model section is hidden.
    hm = cfg.get("hires_model")
    if isinstance(hm, dict) and bool(hm.get("enabled")):
        enabled = True
        if not str(hm.get("model") or "").strip():
            err("", "hires_model.model", "Choose a checkpoint for the HiRes model")
        v = hm.get("cfg")
        if v is not None and v != "":
            n = _num(v)
            if n is None or n < 0 or n > 100:
                err("", "hires_model.cfg", "HiRes CFG must be a number from 0 to 100")
        v = hm.get("clip_skip")
        if v is not None and v != "":
            n = _num(v)
            if not _is_int(n) or n < -24 or n > 24:
                err("", "hires_model.clip_skip", "HiRes clip skip must be a whole number from -24 to 24")
        if not _lora_stack_ok(hm.get("lora")):
            err("", "hires_model.lora", "LoRA stack must be name:model:clip entries joined with +")
        mt = str(hm.get("model_type") or "checkpoint")
        if mt not in _HIRES_MODEL_TYPES:
            err("", "hires_model.model_type", f"Unknown model type '{mt}'")
        elif mt != "checkpoint":
            tes = hm.get("text_encoders")
            if not isinstance(tes, list) or not [t for t in tes if isinstance(t, str) and t.strip()]:
                err("", "hires_model.text_encoders", "Choose the text encoder(s) for this diffusion model")
            if str(hm.get("vae") or "").strip() in ("", "Default", "None"):
                err("", "hires_model.vae", "A diffusion model has no bundled VAE: pick one")
        v = hm.get("steps")
        if v is not None and v != "":
            n = _num(v)
            if not _is_int(n) or n < 1 or n > 150:
                err("", "hires_model.steps", "HiRes steps must be a whole number from 1 to 150")
        if mt in _REFERENCE_EDIT_TYPES:
            if not str(hm.get("edit_prompt") or "").strip():
                err("", "hires_model.edit_prompt", "Write the edit prompt (the image is <Picture 1>)")
            for pi, pipe in enumerate(cfg.get("pipelines") or []):
                if not isinstance(pipe, dict) or pipe.get("active", True) is False:
                    continue
                steps = pipe.get("steps")
                for si, step in enumerate(steps if isinstance(steps, list) else []):
                    if not isinstance(step, dict) or step.get("active", True) is False:
                        continue
                    if (step.get("mode") or "hires_only") not in _REFERENCE_EDIT_MODES:
                        err(f"p{pi}.s{si}", "mode", "An H3 Image edit model runs HiRes only (or SeedVR2) steps")
        if enabled and not _any_hires_step(cfg):
            warn("", "hires_model.enabled", "HiRes model is set but no step runs a HiRes pass")
    return errors, warnings


def _lora_stack_ok(stack):
    """True for "", None, "None" or "name[:m[:c]] + name2..." with numeric strengths (twin of the JS rule)."""
    if stack is None or stack == "":
        return True
    if not isinstance(stack, str):
        return False
    if stack.strip() in ("", "None"):
        return True
    for part in stack.split("+"):
        segs = [s.strip() for s in part.strip().split(":")]
        if not segs[0] or len(segs) > 3:
            return False
        if any(_num(s) is None for s in segs[1:]):
            return False
    return True


def _any_hires_step(cfg):
    """True when an ACTIVE step of an ACTIVE pipeline runs a HiRes pass."""
    for pipe in cfg.get("pipelines") or []:
        if not isinstance(pipe, dict) or pipe.get("active", True) is False:
            continue
        steps = pipe.get("steps")
        for step in steps if isinstance(steps, list) else []:
            if not isinstance(step, dict) or step.get("active", True) is False:
                continue
            if (step.get("mode") or "hires_only") in _HIRES_MODES:
                return True
    return False


# =============================================================================
# HIRES MODEL OVERRIDE (pure helpers)
# =============================================================================
_HIRES_TAG_PREFIX = "upscale_hires_"


def _hires_override(upscale_config):
    """The normalized HiRes model override of an upscale_config, or None (disabled / missing / blank model).
    -> {"model", "vae" ("" = session default), "lora" ("None" = none), "sampler", "scheduler" ("" = keep the
    image's), "cfg" (float | None), "clip_skip" (int | None)}."""
    hm = upscale_config.get("hires_model") if isinstance(upscale_config, dict) else None
    if not isinstance(hm, dict) or not hm.get("enabled"):
        return None
    model = str(hm.get("model") or "").strip()
    if not model:
        return None
    vae = str(hm.get("vae") or "").strip()
    if vae in ("Default", "None"):
        vae = ""
    lora = " + ".join(p.strip() for p in str(hm.get("lora") or "").split("+") if p.strip()) or "None"
    cfg_v = _num(hm.get("cfg"))
    cs = _num(hm.get("clip_skip"))
    st = _num(hm.get("steps"))
    model_type = str(hm.get("model_type") or "checkpoint").strip() or "checkpoint"
    tes = hm.get("text_encoders")
    gguf = hm.get("gguf_options")
    return {
        "model": model, "vae": vae, "lora": lora,
        "model_type": model_type,
        "reference_edit": model_type in _REFERENCE_EDIT_TYPES,
        "edit_prompt": str(hm.get("edit_prompt") or "").strip(),
        "text_encoders": [t.strip() for t in tes if isinstance(t, str) and t.strip()] if isinstance(tes, list) else [],
        "clip_type": str(hm.get("clip_type") or "").strip(),
        "gguf_options": gguf if isinstance(gguf, dict) else None,
        "sampler": str(hm.get("sampler") or "").strip(),
        "scheduler": str(hm.get("scheduler") or "").strip(),
        "cfg": cfg_v,
        "clip_skip": int(cs) if _is_int(cs) else None,
        "steps": int(st) if _is_int(st) and st >= 1 else None,
    }


def _effective_item(item, override):
    """A copy of the manifest item with sampler / scheduler / cfg / clip_skip replaced where the override
    sets them. The seed (and everything else) stays the image's own."""
    eff = dict(item)
    if not override:
        return eff
    for key in ("sampler", "scheduler"):
        if override.get(key):
            eff[key] = override[key]
    if override.get("cfg") is not None:
        eff["cfg"] = override["cfg"]
    if override.get("clip_skip") is not None:
        eff["clip_skip"] = override["clip_skip"]
    if override.get("steps"):
        eff["steps"] = override["steps"]   # used when the step's own HiRes steps is 0
    return eff


def _tag_hires_output(meta, override):
    """Stamp the upscale_hires_* keys on an output entry (in place; returns meta). Stale tags inherited from
    the source are dropped first, so with no override this just cleans."""
    for k in [k for k in meta if isinstance(k, str) and k.startswith(_HIRES_TAG_PREFIX)]:
        del meta[k]
    if not override:
        return meta
    meta["upscale_hires_model"] = override["model"]
    if override.get("model_type") and override["model_type"] != "checkpoint":
        meta["upscale_hires_model_type"] = override["model_type"]
        if override.get("text_encoders"):
            meta["upscale_hires_text_encoders"] = list(override["text_encoders"])
    if override.get("steps"):
        meta["upscale_hires_steps"] = override["steps"]
    if override.get("reference_edit") and override.get("edit_prompt"):
        meta["upscale_hires_edit_prompt"] = override["edit_prompt"]
    if override.get("lora") and override["lora"] != "None":
        meta["upscale_hires_lora"] = override["lora"]
    if override.get("vae"):
        meta["upscale_hires_vae"] = override["vae"]
    for key in ("sampler", "scheduler"):
        if override.get(key):
            meta["upscale_hires_" + key] = override[key]
    if override.get("cfg") is not None:
        meta["upscale_hires_cfg"] = override["cfg"]
    if override.get("clip_skip") is not None:
        meta["upscale_hires_clip_skip"] = override["clip_skip"]
    return meta


def _reference_canvas(width, height, ratio, multiple=_H3_CANVAS_MULTIPLE):
    """(w, h) of a reference-edit output: the source scaled by ratio, each side rounded to the canvas multiple."""
    w = max(multiple, int(round(width * ratio / multiple)) * multiple)
    h = max(multiple, int(round(height * ratio / multiple)) * multiple)
    return w, h


def _edit_prompt_for(override, item):
    """The override's edit prompt with {prompt} replaced by the image's own positive prompt."""
    return override.get("edit_prompt", "").replace("{prompt}", str(item.get("positive") or ""))


def _h3_reference_edit(model, clip, vae, ref_pil, prompt, width, height, seed, steps, cfg, sampler, scheduler):
    """MiniMax H3 Image edit of ref_pil (= <Picture 1>): conditioning node -> KSampler (zeroed negative,
    denoise 1) -> VAE decode. -> (PIL image, seconds)."""
    import nodes
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
    t0 = time.time()
    # this runs on the upscale thread, outside ComfyUI's executor: no autograd (memory, and decode -> numpy)
    with torch.inference_mode():
        ref = torch.from_numpy(np.array(ref_pil.convert("RGB")).astype(np.float32) / 255.0).unsqueeze(0)
        out = MiniMaxH3ImageConditioning.execute(clip=clip, prompt=prompt, width=int(width), height=int(height),
                                                 vae=vae, images={"image_1": ref})
        res = getattr(out, "args", None) or getattr(out, "result", None) or out
        positive, latent = res[0], res[1]
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        samples = nodes.common_ksampler(model, int(seed), int(steps), float(cfg), sampler, scheduler,
                                        positive, negative, latent, denoise=1.0)[0]
        images = vae.decode(samples["samples"])
        if images.dim() == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        arr = (images[0].detach().clamp(0, 1).float().cpu().numpy() * 255.0).round().astype(np.uint8)
    return PILImage.fromarray(arr), time.time() - t0


def validate_upscale_config(cfg):
    """Server-side guard for POST /config_tester/upscale_images: a list of error strings (empty = ok)."""
    errors, _warnings = _validate_upscale(cfg)
    return [(f"{e['path']}: " if e["path"] else "") + e["msg"] for e in errors]


# =============================================================================
# JOB BOOKKEEPING
# =============================================================================
def _prune_jobs(max_age=3600, now=None):
    """Forget finished jobs older than max_age seconds (running jobs are never pruned)."""
    now = time.time() if now is None else now
    with _jobs_lock:
        for jid, job in list(_upscale_jobs.items()):
            if job.get("status") in _ACTIVE_STATES or job.get("status") == "running":
                continue
            fin = job.get("finished_at")
            if fin is not None and now - fin > max_age:
                del _upscale_jobs[jid]


def _is_active(job):
    return job.get("status") == "running"


def start_upscale_job(session_name, image_ids, upscale_config, all_favorited=False):
    """
    Start an async upscale job. Returns (job_id, error) immediately.
    The actual work runs in a background thread. Only one job may run per session
    (two jobs would both rewrite the same manifest).
    """
    import folder_paths
    _prune_jobs()
    with _jobs_lock:
        for other in _upscale_jobs.values():
            if other.get("session_name") == session_name and _is_active(other):
                return None, ALREADY_RUNNING_MSG

    benchmarks_dir = os.path.realpath(os.path.join(folder_paths.get_output_directory(), "benchmarks"))
    session_dir = os.path.join(benchmarks_dir, session_name)
    manifest_path = os.path.join(session_dir, "manifest.json")
    images_dir = os.path.join(session_dir, "images")

    if not os.path.exists(manifest_path):
        return None, "Manifest not found"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    items = manifest_data.get("items", [])
    meta = manifest_data.get("meta", {})

    # Resolve image list
    if all_favorited:
        target_items = [item for item in items if item.get("favorited")]
    else:
        id_set = set(image_ids) if image_ids else set()
        target_items = [item for item in items if item.get("id") in id_set]

    if not target_items:
        return None, "No matching images found"

    job_id = f"upscale_{uuid.uuid4().hex[:12]}"
    job = {
        "id": job_id,
        "session_name": session_name,
        "status": "running",
        "completed": 0,
        "total": len(target_items),
        "outputs": 0,
        "current_image": "",
        "current_step": "",
        "error": None,
        "cancel": threading.Event(),
        "started_at": time.time(),
        "finished_at": None,
    }
    with _jobs_lock:
        for other in _upscale_jobs.values():     # re-check: the manifest read above is not under the lock
            if other.get("session_name") == session_name and _is_active(other):
                return None, ALREADY_RUNNING_MSG
        _upscale_jobs[job_id] = job

    thread = threading.Thread(
        target=_run_upscale_thread,
        args=(job, target_items, upscale_config, meta, manifest_data, manifest_path, images_dir, session_name),
        daemon=True
    )
    thread.start()

    return job_id, None


def _public_status(job):
    status = job["status"]
    if status == "running" and job["cancel"].is_set():
        status = "cancelling"
    return status


def get_upscale_status(job_id):
    """Get status of an upscale job."""
    job = _upscale_jobs.get(job_id)
    if not job:
        return {"status": "not_found"}
    return {
        "status": _public_status(job),
        "completed": job["completed"],
        "total": job["total"],
        "outputs": job.get("outputs", 0),
        "current_image": job.get("current_image", ""),
        "current_step": job.get("current_step", ""),
        "error": job.get("error"),
    }


def list_upscale_jobs(session_name=None):
    """Summaries of the known jobs (optionally for one session), newest first."""
    with _jobs_lock:
        jobs = [j for j in _upscale_jobs.values() if session_name in (None, "", j.get("session_name"))]
    jobs.sort(key=lambda j: j.get("started_at") or 0, reverse=True)
    return [{"job_id": j["id"], "status": _public_status(j), "completed": j["completed"], "total": j["total"]}
            for j in jobs]


def cancel_upscale_job(job_id):
    """Signal an upscale job to stop. -> {"cancelled": bool, "status": str}. True only for a running job
    (calling it again while it winds down is harmless)."""
    job = _upscale_jobs.get(job_id)
    if not job:
        return {"cancelled": False, "status": "not_found"}
    if job["status"] == "running":
        job["cancel"].set()
        return {"cancelled": True, "status": "cancelling"}
    return {"cancelled": False, "status": job["status"]}


def _cancellable_model(model, cancel_event):
    """A clone of `model` whose unet function wrapper raises UpscaleCancelled once cancel_event is set.
    The raise happens between sampler steps (every model call), so a cancel lands within one step.
    An existing wrapper is chained, never replaced."""
    m = model.clone()
    prev = (getattr(m, "model_options", None) or {}).get("model_function_wrapper")

    def _wrapper(apply_model, args):
        if cancel_event.is_set():
            raise UpscaleCancelled()
        if prev is not None:
            return prev(apply_model, args)
        return apply_model(args["input"], args["timestep"], **args["c"])

    m.set_model_unet_function_wrapper(_wrapper)
    return m


def _clean_vram():
    try:
        mm.soft_empty_cache()
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _drive_upscale_items(job, target_items, process_item, on_item_done=None, on_progress=None, on_finish=None):
    """Run process_item(item, produced) over target_items with the cancel / progress semantics.

    produced is a list the callee appends every manifest entry it creates, so whatever an item
    finished before a cancel (or an error) is kept. Cancel is honoured before each item and when
    process_item raises UpscaleCancelled. Returns "complete" or "cancelled" (errors propagate after
    the partial entries were handed to on_item_done). The driver owns job status / counters."""
    total = len(target_items)
    cancelled = False
    for idx, item in enumerate(target_items):
        if job["cancel"].is_set():
            cancelled = True
            break
        produced = []
        try:
            process_item(item, produced)
        except UpscaleCancelled:
            cancelled = True
        except Exception:
            if produced:
                job["outputs"] += len(produced)
                if on_item_done:
                    on_item_done(item, produced)
            raise
        if produced:
            job["outputs"] += len(produced)
            if on_item_done:
                on_item_done(item, produced)
        if cancelled:
            break
        job["completed"] = idx + 1
        if on_progress:
            on_progress(job["completed"], total)
    state = "cancelled" if cancelled else "complete"
    if on_finish:
        try:
            on_finish(state)
        except Exception as e:
            print(f"[DashboardUpscale] ⚠️ final progress event failed: {e}")
    job["finished_at"] = time.time()
    job["status"] = state
    return state


def _save_and_stamp(pil, path, fmt, meta, pack):
    """Write the image in the session's format and embed the nodes workflow (PNG/WEBP; never raises)."""
    if fmt == "png":
        pil.save(path, format="PNG")
    elif fmt in ("jpg", "jpeg"):
        pil.save(path, format="JPEG", quality=95)
    else:
        pil.save(path, format="WEBP", quality=95)
    comfy_nodes_workflow.stamp_file(path, meta, enabled=pack)


def _send(PromptServer, event, payload):
    if PromptServer is None:
        return
    try:
        PromptServer.instance.send_sync(event, payload)
    except Exception:
        pass


def _run_upscale_thread(job, target_items, upscale_config, meta, manifest_data, manifest_path, images_dir, session_name):
    """
    Background thread that runs the upscale pipeline on each image.
    Loads the session's model/VAE/CLIP, encodes prompts, runs pipeline chains.
    """
    try:
        pipelines = upscale_config.get("pipelines", [])
        if not pipelines:
            job["status"] = "error"
            job["error"] = "No upscale pipelines configured"
            job["finished_at"] = time.time()
            return

        # Resolve image format from manifest meta (written by orchestrator)
        _raw_fmt = meta.get("image_format", "webp")
        _fmt = (_raw_fmt or "webp").lower().strip()
        if _fmt not in ("webp", "png", "jpg", "jpeg"):
            _fmt = "webp"
        _ext = "jpg" if _fmt in ("jpg", "jpeg") else _fmt

        # Load model, VAE, CLIP for conditioning
        model_name = meta.get("model", "") or ""
        vae_name = meta.get("vae", "")

        # If meta.model is empty/missing (legacy manifests, manifests written before
        # meta.model was recorded), fall back to the first non-empty item.model in
        # the target set. Items always store their own model name.
        if not model_name:
            for _it in target_items:
                _it_model = (_it.get("model", "") or "").strip()
                if _it_model:
                    model_name = _it_model
                    print(f"[DashboardUpscale] meta.model is empty; using first item's model: {model_name}")
                    break

        # Validate the checkpoint exists before calling load_checkpoint. Without
        # this guard, a missing file ends up at comfy/utils.py:load_torch_file(None,
        # ...) and crashes with the cryptic "'NoneType' object has no attribute
        # 'lower'". Common cause: manifest copied from another machine where the
        # checkpoint isn't installed; or manifest entry has model=None.
        # HiRes model override: sample every HiRes pass through another checkpoint (+ LoRA stack)
        override = _hires_override(upscale_config)

        def _fail(msg):
            job["status"] = "error"
            job["error"] = msg
            job["finished_at"] = time.time()
            print(f"[DashboardUpscale] ❌ {msg}")

        def _exists(folder, name):
            try:
                import folder_paths as _fp_check
                return _fp_check.get_full_path(folder, name) is not None
            except Exception:
                return False

        lora_defs = []
        if override:
            model_name = override["model"]
            if override["model_type"] == "checkpoint":
                if not _exists("checkpoints", model_name):
                    _fail(f"HiRes model checkpoint '{model_name}' not found in ComfyUI/models/checkpoints/. "
                          f"Pick an installed checkpoint, or turn the HiRes model override off.")
                    return
            else:
                # a diffusion / GGUF model: the file lives in one of the unet folders, text encoders are separate
                # files and there is no bundled VAE
                if not any(_exists(folder, model_name) for folder in ("unet_gguf", "unet", "diffusion_models")):
                    _fail(f"HiRes model '{model_name}' not found in ComfyUI/models/diffusion_models/ (or unet, unet_gguf).")
                    return
                for _te in override["text_encoders"]:
                    if not any(_exists(folder, _te) for folder in ("text_encoders", "clip", "clip_gguf")):
                        _fail(f"HiRes model text encoder '{_te}' not found in ComfyUI/models/text_encoders/.")
                        return
                if not override["text_encoders"]:
                    _fail("HiRes model: a diffusion model needs at least one text encoder.")
                    return
                if not override["vae"]:
                    _fail("HiRes model: a diffusion model has no bundled VAE, pick one.")
                    return
            if override["vae"]:
                vae_name = override["vae"]
                if not _exists("vae", vae_name):
                    _fail(f"HiRes model VAE '{vae_name}' not found in ComfyUI/models/vae/.")
                    return
            if override["lora"] != "None":
                from .config_utils import parse_lora_definition
                try:
                    lora_defs = parse_lora_definition(override["lora"])
                except (ValueError, TypeError) as e:
                    _fail(f"HiRes model LoRA stack '{override['lora']}' could not be read: {e}")
                    return
                for _ln, _lm, _lc in lora_defs:
                    if not _exists("loras", _ln):
                        _fail(f"HiRes model LoRA '{_ln}' not found in ComfyUI/models/loras/.")
                        return
        elif not model_name or not _exists("checkpoints", model_name):
            _fail(
                f"Checkpoint '{model_name or '(empty)'}' not found in "
                f"ComfyUI/models/checkpoints/. The session manifest references it but "
                f"the file is not installed on this machine. Copy the .safetensors "
                f"file over, or regenerate the images on this machine first."
            )
            return

        # VRAM hygiene before load_checkpoint: the previous workflow's model handles
        # may still be Python-referenced and won't be evicted by ComfyUI's LRU on a
        # new load_checkpoint call. soft_empty_cache + gc.collect releases those
        # before we add the upscale session's checkpoint on top. Critical for
        # Florence2 mode on small-VRAM cards (otherwise prior SDXL gen + new SDXL
        # session + Florence2 = OOM during beam search).
        _clean_vram()

        if override:
            print(f"[DashboardUpscale] HiRes model override: {model_name} ({override['model_type']})")
        print(f"[DashboardUpscale] \U0001f504 Loading model: {model_name}")
        if override and override["model_type"] != "checkpoint":
            loaded_model, loaded_clip, loaded_vae = load_diffusion_model_and_clip(
                model_name=model_name,
                model_type="diffusion_model" if override["reference_edit"] else override["model_type"],
                text_encoder_paths=list(override["text_encoders"]),
                clip_type_str=override["clip_type"] or ("minimax" if override["reference_edit"] else "stable_diffusion"),
                gguf_options=override["gguf_options"],
                use_remote_vae=False,
            )
        else:
            loaded_model, loaded_clip, loaded_vae = load_checkpoint(
                target_model_name=model_name,
                ckpt_name=model_name,  # Same as target since we're loading directly
                use_remote_vae=False,
            )

        if override and lora_defs:
            from .lora_utils import load_loras_to_model, LoRAFileNotFoundError
            print(f"[DashboardUpscale] HiRes model override LoRAs: {override['lora']}")
            try:
                loaded_model, loaded_clip, _incompatible = load_loras_to_model(loaded_model, loaded_clip, lora_defs)
            except LoRAFileNotFoundError as e:
                _fail(f"HiRes model LoRA '{getattr(e, 'lora_name', '') or override['lora']}' not found in "
                      f"ComfyUI/models/loras/.")
                return

        if vae_name and vae_name != "None" and vae_name != "Default":
            print(f"[DashboardUpscale] \U0001f504 Loading VAE: {vae_name}")
            loaded_vae = load_vae_by_name(vae_name)

        # One cancellable clone for the whole job: every sampler step (hires, tiled hires) checks the event.
        cancellable = _cancellable_model(loaded_model, job["cancel"])

        # Get PromptServer for sending events
        PromptServer = None
        try:
            import server as comfy_server
            PromptServer = comfy_server.PromptServer
            # Ensure last_prompt_id exists — KSampler progress callbacks require it
            if PromptServer.instance is not None and not hasattr(PromptServer.instance, 'last_prompt_id'):
                PromptServer.instance.last_prompt_id = f"dashboard_upscale_{job['id']}"
        except Exception:
            pass

        ctx = {
            "job": job, "upscale_config": upscale_config, "meta": meta, "manifest_data": manifest_data,
            "images_dir": images_dir, "session_name": session_name, "fmt": _fmt, "ext": _ext,
            "vae": loaded_vae, "model": cancellable, "clip": loaded_clip,
            "hires_override": override, "effective_model_name": model_name,
            "conditioning_cache": {"positive": {}, "negative": {}},
            "pack": bool((meta.get("session_settings") or {}).get("pack_nodes_metadata")),
        }
        started = time.time()
        total = len(target_items)

        def on_item_done(item, produced):
            save_manifest(manifest_path, manifest_data)
            # Send exactly the entries this item produced (they were inserted at index 0)
            _send(PromptServer, "ultimate_grid.update_data", {
                "session_name": session_name,
                "new_items": list(produced),
            })

        def on_progress(done, total_):
            _send(PromptServer, "ultimate_grid.progress", {
                "session_name": session_name,
                "current_job": done,
                "total_jobs": total_,
                "progress_pct": int((done / total_) * 100),
                "eta_str": "",
                "avg_duration": 0,
                "last_duration": 0,
                "phase": "upscaling",
            })
            print(f"[DashboardUpscale] \U0001f504 Upscaled {done}/{total_}: {job.get('current_image', '')}")

        def on_finish(state):
            done = job["completed"]
            if state == "cancelled":
                _send(PromptServer, "ultimate_grid.progress", {
                    "session_name": session_name,
                    "phase": "upscaling",
                    "state": "cancelled",
                    "current_job": done,
                    "total_jobs": total,
                    "progress_pct": int((done / total) * 100) if total else 0,
                    "eta_str": "",
                    "avg_duration": 0,
                    "last_duration": 0,
                })
            else:
                elapsed = time.time() - started
                _send(PromptServer, "ultimate_grid.progress", {
                    "session_name": session_name,
                    "phase": "upscaling",
                    "complete": True,
                    "total_generated": job.get("outputs", 0),
                    "total_elapsed": f"{int(elapsed)}s",
                    "avg_duration": round(elapsed / total, 1) if total else 0,
                })

        state = _drive_upscale_items(
            job, target_items,
            lambda item, produced: _upscale_one_item(ctx, item, produced),
            on_item_done, on_progress, on_finish)

        if state == "cancelled":
            print(f"[DashboardUpscale] \U0001f6d1 Cancelled: {job['completed']}/{total} images done, "
                  f"{job.get('outputs', 0)} new images kept")
        else:
            print(f"[DashboardUpscale] ✅ Complete: {job['completed']}/{job['total']} images upscaled")

    except Exception as e:
        import traceback
        traceback.print_exc()
        job["status"] = "error"
        job["error"] = str(e)
        job["finished_at"] = time.time()
        print(f"[DashboardUpscale] ❌ Error: {e}")
    finally:
        # Always attempt cleanup on any exit path
        _clean_vram()


def _upscale_one_item(ctx, item, produced):
    """Upscale one manifest image through every active pipeline. Every manifest entry created is
    inserted at index 0 of manifest_data["items"] AND appended to `produced`. Raises UpscaleCancelled."""
    import itertools as up_itertools
    import random as up_random

    job = ctx["job"]
    upscale_config = ctx["upscale_config"]
    meta = ctx["meta"]
    manifest_data = ctx["manifest_data"]
    images_dir = ctx["images_dir"]
    session_name = ctx["session_name"]
    _fmt, _ext, pack = ctx["fmt"], ctx["ext"], ctx["pack"]
    loaded_vae = ctx["vae"]
    patched_model = ctx["model"]
    patched_clip = ctx["clip"]
    conditioning_cache = ctx["conditioning_cache"]
    pipelines = upscale_config.get("pipelines", [])
    override = ctx.get("hires_override")
    # The item as the HiRes passes should see it: the override's sampler / scheduler / cfg / clip_skip
    # replace the image's own, the seed stays. `item` itself stays the SOURCE (output entries copy it).
    eff_item = _effective_item(item, override)

    # Never inherit the source's metrics; recompute them only when the source had
    # them. This thread must not read generation-run state, so the spec is explicit.
    item_metrics_spec = image_metrics.spec_from_item(item)
    _check_cancel(job)

    # Extract filename from manifest item — may be in "filename" or parsed from "file" URL
    filename = item.get("filename", "")
    if not filename and item.get("file"):
        fname_match = re.search(r'filename=([^&]+)', item["file"])
        if fname_match:
            filename = fname_match.group(1)
    job["current_image"] = filename
    image_path = os.path.join(images_dir, filename)

    if not os.path.exists(image_path):
        print(f"[DashboardUpscale] ⚠️ File not found: {filename}, skipping")
        return

    reference_edit = bool(override and override.get("reference_edit"))

    # Load image and VAE-encode to latent (a reference edit hands the picture itself to the model)
    try:
        pil_image = PILImage.open(image_path).convert("RGB")
        if reference_edit:
            result_latent = None
        else:
            img_array = np.array(pil_image).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_array).unsqueeze(0)
            encoded = loaded_vae.encode(img_tensor[:, :, :, :3])
            result_latent = {"samples": encoded}
    except Exception as e:
        print(f"[DashboardUpscale] ⚠️ Failed to load/encode {filename}: {e}")
        return

    # Get conditioning
    pos_prompt = item.get("positive", meta.get("positive", ""))
    neg_prompt = item.get("negative", meta.get("negative", ""))
    clip_skip = eff_item.get("clip_skip", 0)

    # One encoder load for the pair (ComfyUI re-prepares the TE on every encode otherwise).
    # A reference edit encodes its own edit prompt together with the picture, per pass.
    if reference_edit:
        final_positive = final_negative = None
    else:
        final_positive, final_negative = encode_pair_cached(
            patched_clip, conditioning_cache, pos_prompt, neg_prompt, clip_skip
        )

    # HiRes prompt adjustment
    hires_positive_cond = final_positive
    hires_prompt_active = False
    hires_prompt_behavior_rt = ""
    hires_prompt_text_rt = ""
    if (not reference_edit and upscale_config.get("hires_prompt_adjust")
            and upscale_config.get("hires_prompt_text", "").strip()):
        hires_prompt_behavior_rt = upscale_config.get("hires_prompt_behavior", "append_end")
        hires_prompt_text_rt = upscale_config["hires_prompt_text"].strip()
        if hires_prompt_behavior_rt == "prepend":
            adjusted = hires_prompt_text_rt + " " + pos_prompt
        elif hires_prompt_behavior_rt == "append_end":
            adjusted = append_to_base(pos_prompt, hires_prompt_text_rt)
        elif hires_prompt_behavior_rt == "replace":
            adjusted = hires_prompt_text_rt
        else:
            adjusted = pos_prompt
        if adjusted not in conditioning_cache["positive"]:
            conditioning_cache["positive"][adjusted] = encode_prompt_with_combinators(patched_clip, adjusted, clip_skip)
        hires_positive_cond = conditioning_cache["positive"][adjusted]
        hires_prompt_active = True

    pipe_w = item.get("width", 512)
    pipe_h = item.get("height", 512)
    total_upscale_duration = 0

    for pipeline_idx, pipeline in enumerate(pipelines):
        _check_cancel(job)
        if pipeline.get("active", True) is False:
            continue
        pipeline_name = pipeline.get("name", f"Pipeline {pipeline_idx + 1}")
        pipeline_steps = pipeline.get("steps", [])
        if not pipeline_steps:
            continue

        pipe_latent = result_latent
        pipe_pil = pil_image          # the picture a reference edit starts from (chained edits use the last one)
        pipe_w_current = pipe_w
        pipe_h_current = pipe_h

        # Flatten steps with repeat
        expanded_steps = []
        for step in pipeline_steps:
            if step.get("active", True) is False:
                continue
            repeat = max(1, int(step.get("repeat", 1)))
            for _ in range(repeat):
                expanded_steps.append(step)

        pipeline_used_hires = False   # any HiRes pass so far in this pipeline sampled with the override

        for step_idx, ucfg in enumerate(expanded_steps):
            _check_cancel(job)
            mode = ucfg.get("mode", "hires_only")
            show_hires = mode in ("hires_only", "model_then_hires")
            show_model = mode in ("model_only", "model_then_hires")
            pipeline_used_hires = pipeline_used_hires or mode in _HIRES_MODES
            step_label = f"{pipeline_name} · step {step_idx + 1}/{len(expanded_steps)}"
            job["current_step"] = step_label

            # --- SeedVR2 upscale mode ---
            if mode == "seedvr2":
                from .image_generation import seedvr2_upscale
                sv_config = ucfg.get("seedvr2", {})
                _check_cancel(job)   # external node call: no way to interrupt it once started
                # Convert source PIL image directly (no latent decoding needed)
                pil_input = PILImage.open(os.path.join(images_dir, filename))
                result_pil, up_w, up_h, sv_duration = seedvr2_upscale(pil_input, sv_config)
                total_upscale_duration += sv_duration

                is_last_step = step_idx == len(expanded_steps) - 1
                if is_last_step:
                    # Create manifest entry, then save the upscaled image
                    upscale_id = int(time.time() * 100000) + up_random.randint(0, 1000)
                    upscaled_filename = f"img_{upscale_id}_upscaled.{_ext}"
                    _up_path = os.path.join(images_dir, upscaled_filename)

                    upscaled_meta = {
                        k: v for k, v in item.items()
                        if k not in ("id", "gen_index", "file", "filename", "upscaled", "width", "height", "duration",
                                     "upscale_source", "upscale_pipeline", "upscale_mode",
                                     "upscale_ratio", "upscale_denoise", "upscale_model", "metrics")
                        and not str(k).startswith(_HIRES_TAG_PREFIX)
                    }
                    upscaled_meta.update({
                        "id": upscale_id,
                        "gen_index": len(manifest_data["items"]),
                        "file": f"/view?filename={upscaled_filename}&type=output&subfolder=benchmarks/{session_name}/images",
                        "filename": upscaled_filename,
                        "width": up_w, "height": up_h,
                        "duration": round(sv_duration, 2),
                        "upscaled": True,
                        **base_dims_of(item),
                        "upscale_source": "dashboard",
                        "upscale_pipeline": pipeline_name,
                        "upscale_mode": "seedvr2",
                        "upscale_model": sv_config.get("dit_model", ""),
                    })
                    _save_and_stamp(result_pil, _up_path, _fmt, upscaled_meta, pack)
                    image_metrics.finalize(upscaled_meta, result_pil, spec=item_metrics_spec)
                    manifest_data["items"].insert(0, upscaled_meta)
                    produced.append(upscaled_meta)
                else:
                    # For chained steps, the next step gets the PIL result
                    pil_input = result_pil
                    pipe_w_current = up_w
                    pipe_h_current = up_h
                continue  # Skip the normal combo loop

            # --- Florence2 Hi-Res Fix mode ---
            if mode == "florence2_hires":
                from .florence2_hires import (
                    run_florence2_step, preflight_florence2,
                    build_florence2_manifest_entry, build_florence2_no_detection_entry,
                )
                import numpy as _np

                # Preflight once per job (cached)
                if not job.get("_florence2_preflighted"):
                    preflight_florence2()
                    job["_florence2_preflighted"] = True

                # Merge top-level step sampling fields into a unified config dict.
                # hires_denoise on the step may be "0.45, 0.65" — Florence2 uses just one
                # value per pass; take the first.
                _hd = str(ucfg.get("hires_denoise", "0.45")).split(",")[0].strip() or "0.45"
                f2_config = {
                    **(ucfg.get("florence2", {}) or {}),
                    "hires_denoise": float(_hd),
                    "hires_steps": int(ucfg.get("hires_steps", 15) or 15),
                    "cfg": float(ucfg.get("cfg", 1.5) or 1.5),
                    "sampler": ucfg.get("sampler", "euler"),
                    "scheduler": ucfg.get("scheduler", "simple"),
                }

                # Source image: load fresh from disk as tensor (1, H, W, 3)
                src_pil = PILImage.open(os.path.join(images_dir, filename)).convert("RGB")
                src_arr = _np.array(src_pil).astype(_np.float32) / 255.0
                src_tensor = torch.from_numpy(src_arr).unsqueeze(0)

                # Per-job checkpoint+lora cache (lazy init)
                if "_florence2_ckpt_cache" not in job:
                    job["_florence2_ckpt_cache"] = {}

                _check_cancel(job)
                if override:
                    # The override checkpoint + LoRA stack are ALREADY applied to the handles passed below, so the
                    # step's item must name that model (same-model short-circuit -> no second load) and carry NO
                    # LoRA of its own (the source's stack would be stacked on top of the override's).
                    f2_item = {**eff_item, "model": override["model"], "lora": "None", "lora_expanded": "None"}
                    f2_session_model = override["model"]
                else:
                    f2_item = item
                    f2_session_model = meta.get("model", "")
                step_result = run_florence2_step(
                    source_image=src_tensor,
                    item=f2_item,
                    step_config=f2_config,
                    fallback_handles=(patched_model, patched_clip, loaded_vae),
                    ckpt_cache=job["_florence2_ckpt_cache"],
                    conditioning_cache=conditioning_cache,
                    positive_prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    clip_skip=clip_skip,
                    # Pass the session's already-loaded model name so Florence2 can
                    # short-circuit duplicate loads when item.model matches it.
                    session_model_name=f2_session_model,
                    # Sampling inside the step checks the job's cancel event between steps
                    model_wrap=lambda m: _cancellable_model(m, job["cancel"]),
                )

                is_last_step = step_idx == len(expanded_steps) - 1

                if step_result.get("status") == "no_detection":
                    sentinel_id = int(time.time() * 100000) + up_random.randint(0, 1000)
                    entry = build_florence2_no_detection_entry(
                        step_result, item,
                        sentinel_id=sentinel_id,
                        current_index=len(manifest_data["items"]),
                        base_dims=base_dims_of(item),
                    )
                    manifest_data["items"].insert(0, entry)
                    produced.append(entry)
                    total_upscale_duration += float(step_result.get("duration", 0))
                    continue

                total_upscale_duration += float(step_result.get("duration", 0))

                if is_last_step:
                    upscale_id = int(time.time() * 100000) + up_random.randint(0, 1000)
                    upscaled_filename = f"img_{upscale_id}_upscaled.{_ext}"
                    _up_path = os.path.join(images_dir, upscaled_filename)
                    result_pil = step_result["image_pil"]

                    entry = build_florence2_manifest_entry(
                        step_result, item,
                        session_name=session_name,
                        pipeline_name=pipeline_name,
                        upscale_id=upscale_id,
                        upscaled_filename=upscaled_filename,
                        current_index=len(manifest_data["items"]),
                        hires_denoise=f2_config["hires_denoise"],
                        base_dims=base_dims_of(item),
                    )
                    # build_florence2_manifest_entry copies the source item: drop its stale hires tags, then tag.
                    # Florence2 samples with the step's own sampler / scheduler / cfg, so only the settings it
                    # really used (model, LoRA, VAE, clip skip) are recorded.
                    _tag_hires_output(entry, {**override, "sampler": "", "scheduler": "", "cfg": None}
                                      if override else None)
                    _save_and_stamp(result_pil, _up_path, _fmt, entry, pack)
                    image_metrics.finalize(entry, result_pil, spec=item_metrics_spec)
                    manifest_data["items"].insert(0, entry)
                    produced.append(entry)
                else:
                    pipe_w_current = step_result["image_width"]
                    pipe_h_current = step_result["image_height"]
                continue  # Skip the normal combo loop

            raw_ratios = str(ucfg.get("upscale_ratios", "1.5"))
            ratios = [float(r.strip()) for r in raw_ratios.split(",") if r.strip()] or [1.5]
            raw_denoise = str(ucfg.get("hires_denoise", "0.3"))
            denoises = [float(d.strip()) for d in raw_denoise.split(",") if d.strip()] or [0.3]
            if reference_edit:
                denoises = [1.0]      # an edit always samples from an empty latent
            models = ucfg.get("upscale_models", []) or [""]

            if show_hires and show_model:
                combos = list(up_itertools.product(models, ratios, denoises))
            elif show_hires:
                combos = list(up_itertools.product([""], ratios, denoises))
            elif show_model:
                combos = list(up_itertools.product(models, [1.0], [0.0]))
            else:
                combos = []

            for combo_idx, combo in enumerate(combos):
                _check_cancel(job)
                job["current_step"] = f"{step_label} · combo {combo_idx + 1}/{len(combos)}"
                up_model, up_ratio, up_denoise = combo
                single_config = {
                    "mode": mode, "upscale_model": up_model,
                    "upscale_ratio": up_ratio, "hires_denoise": up_denoise,
                    "hires_steps": ucfg.get("hires_steps", 0),
                    "tiled_vae": ucfg.get("tiled_vae", False),
                    "tile_size": ucfg.get("tile_size", 512),
                    "upscale_size": ucfg.get("upscale_size", "2.0"),
                    "resize_method": ucfg.get("resize_method", "bilinear"),
                    "hires_tiled_sampling": ucfg.get("hires_tiled_sampling", False),
                    "hires_tile_width": ucfg.get("hires_tile_width", 512),
                    "hires_tile_height": ucfg.get("hires_tile_height", 512),
                    "hires_mask_blur": ucfg.get("hires_mask_blur", 8),
                    "hires_tile_padding": ucfg.get("hires_tile_padding", 32),
                    "hires_force_uniform_tiles": ucfg.get("hires_force_uniform_tiles", False)
                }

                if reference_edit:
                    edit_w, edit_h = _reference_canvas(pipe_pil.size[0], pipe_pil.size[1], up_ratio)
                    hs = _num(ucfg.get("hires_steps", 0))
                    edit_steps = int(hs) if _is_int(hs) and hs >= 1 else int(eff_item.get("steps") or 20)
                    upscale_result, upscale_duration = _h3_reference_edit(
                        patched_model, patched_clip, loaded_vae, pipe_pil, _edit_prompt_for(override, item),
                        edit_w, edit_h, eff_item.get("seed", 0) or 0, edit_steps, eff_item.get("cfg", 1.0),
                        eff_item.get("sampler") or "euler", eff_item.get("scheduler") or "simple")
                    pipe_pil = upscale_result
                else:
                    up_positive = hires_positive_cond if (show_hires and hires_prompt_active) else final_positive
                    upscale_result, upscale_duration = upscale_image(
                        pipe_latent, loaded_vae, patched_model, single_config,
                        eff_item, up_positive, final_negative, pipe_w_current, pipe_h_current
                    )

                is_last_step = step_idx == len(expanded_steps) - 1
                is_last_combo = combo == combos[-1]
                is_final_output = is_last_step and is_last_combo

                up_metrics_sink = {}
                up_metrics_img = None
                if isinstance(upscale_result, dict) and "samples" in upscale_result:
                    up_metrics_img = upscaled_pil = decode_latent_with_vae(
                        loaded_vae, upscale_result["samples"],
                        metrics_sink=up_metrics_sink if (is_final_output and item_metrics_spec) else None,
                        metrics_spec=item_metrics_spec)
                    up_w, up_h = upscaled_pil.size
                    out_pil = upscaled_pil
                elif isinstance(upscale_result, PILImage.Image):
                    up_metrics_img = upscale_result
                    up_w, up_h = upscale_result.size
                    out_pil = upscale_result
                else:
                    continue

                if not is_final_output:
                    if isinstance(upscale_result, dict) and "samples" in upscale_result:
                        pipe_latent = upscale_result
                    pipe_w_current = up_w
                    pipe_h_current = up_h
                    continue

                upscale_id = int(time.time() * 100000) + up_random.randint(0, 1000)
                upscaled_filename = f"img_{upscale_id}_upscaled.{_ext}"
                _up_path = os.path.join(images_dir, upscaled_filename)

                # Create manifest entry — copy source item fields, override with upscale info
                upscaled_meta = {
                    k: v for k, v in item.items()
                    if k not in ("id", "gen_index", "file", "filename", "upscaled", "width", "height", "duration",
                                 "upscale_source", "upscale_pipeline", "upscale_mode",
                                 "upscale_ratio", "upscale_denoise", "upscale_model", "metrics")
                    and not str(k).startswith(_HIRES_TAG_PREFIX)
                }
                # gen_index: place upscaled images at the end (newest) since they were just created
                # Use current manifest length so each new upscale gets the next sequential position
                upscale_gen_index = len(manifest_data["items"])

                upscaled_meta.update({
                    "id": upscale_id,
                    "gen_index": upscale_gen_index,
                    "file": f"/view?filename={upscaled_filename}&type=output&subfolder=benchmarks/{session_name}/images",
                    "filename": upscaled_filename,
                    "width": up_w,
                    "height": up_h,
                    "duration": round(upscale_duration, 2),
                    "upscaled": True,
                    **base_dims_of(item),
                    "upscale_source": "dashboard",
                    "upscale_pipeline": pipeline_name,
                    "upscale_mode": mode,
                    "upscale_ratio": up_ratio,
                    "upscale_denoise": up_denoise,
                })
                if up_model:
                    upscaled_meta["upscale_model"] = up_model
                if hires_prompt_active:
                    upscaled_meta["hires_prompt_behavior"] = hires_prompt_behavior_rt
                    upscaled_meta["hires_prompt_text"] = hires_prompt_text_rt
                # a pipeline of model_only steps never samples, so it never used the override; one HiRes pass
                # anywhere in the chain did, even when a model-only step came after it
                if pipeline_used_hires:
                    _tag_hires_output(upscaled_meta, override)

                _save_and_stamp(out_pil, _up_path, _fmt, upscaled_meta, pack)
                image_metrics.finalize(upscaled_meta, up_metrics_img, up_metrics_sink, spec=item_metrics_spec)
                manifest_data["items"].insert(0, upscaled_meta)
                produced.append(upscaled_meta)
