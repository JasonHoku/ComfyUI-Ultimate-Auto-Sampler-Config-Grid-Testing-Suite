// ============================================================================
// UPSCALE EDIT — pure helpers for the dashboard upscale modal (no DOM, node-testable).
// Step defaults (moved here from logic_upscale_modal.js; the modal keeps calling the same global
// names), config normalisation, validation (mirrored by upscale_runner.validate_upscale_config
// through tests/fixtures/upscale_validation_cases.json), reordering, equality, preset shape and the
// output counter. Loaded right BEFORE logic_upscale_modal.js; all files share one inlined script scope.
// ============================================================================

// Default Florence2 Hi-Res Fix options — mirrors createDefaultFlorence2Options()
// in conf-builder-config-management.js. Keep these two in sync if you change either.
function _defaultFlorence2Options() {
    return {
        model: "microsoft/Florence-2-base",
        text_input: "face",
        output_mask_select: "",
        max_new_tokens: 1024,
        florence2_input_mp: 0.5,
        target_megapixels: 1.0,
        crop_padding: 64,
        min_crop_resolution: 0,       // No floor — Florence2's polygon decides
        max_crop_resolution: 99999,   // No ceiling — paste-back natural cap is the image itself
        grow_expand: 32,
        feather_left: 128,
        feather_top: 128,
        feather_right: 128,
        feather_bottom: 128,
        model_source: "from_manifest",
        on_no_detection: "skip"
    };
}

// Default SeedVR2 options — matches SeedVR2 node defaults
function _defaultSeedVR2Options() {
    return {
        dit_model: "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
        resolution: 1080,
        max_resolution: 0,
        seed: 42,
        color_correction: "lab",
        batch_size: 1,
        input_noise_scale: 0.0,
        latent_noise_scale: 0.0,
        blocks_to_swap: 0,
        attention_mode: "sdpa",
        offload_device: "cpu",
        cache_model: false,
        encode_tiled: false,
        encode_tile_size: 1024,
        encode_tile_overlap: 128,
        decode_tiled: false,
        decode_tile_size: 1024,
        decode_tile_overlap: 128,
        vae_offload_device: "none",
        vae_cache_model: false
    };
}

// Default upscale step config — ALL fields matching the Builder UI's createDefaultStep()
function _defaultUpscaleStep() {
    return {
        active: true,
        mode: "hires_only",
        repeat: 1,
        upscale_models: [],
        upscale_ratios: "1.5",
        upscale_size: "2.0",
        hires_denoise: "0.3",
        hires_steps: 0,
        tiled_vae: false,
        tile_size: 512,
        tile_overlap: 64,
        temporal_size: 512,
        temporal_overlap: 64,
        resize_method: "bilinear",
        hires_tiled_sampling: false,
        hires_tile_width: 512,
        hires_tile_height: 512,
        hires_mask_blur: 8,
        hires_tile_padding: 32,
        hires_force_uniform_tiles: false,
        seedvr2: _defaultSeedVR2Options(),
        florence2: _defaultFlorence2Options()
    };
}

// Ensure a step has all required fields (migration/defaults) — mirrors Builder's ensureStepFields()
function _ensureUpscaleStepFields(step) {
    if (step.active === undefined) step.active = true;
    if (!step.mode) step.mode = "hires_only";
    if (!step.repeat || step.repeat < 1) step.repeat = 1;
    if (!step.upscale_models) step.upscale_models = [];
    if (!step.upscale_ratios) step.upscale_ratios = "1.5";
    if (!step.upscale_size) step.upscale_size = "2.0";
    if (!step.hires_denoise) step.hires_denoise = "0.3";
    if (step.hires_steps === undefined) step.hires_steps = 0;
    if (step.tiled_vae === undefined) step.tiled_vae = false;
    if (!step.tile_size) step.tile_size = 512;
    if (!step.tile_overlap) step.tile_overlap = 64;
    if (!step.temporal_size) step.temporal_size = 512;
    if (!step.temporal_overlap) step.temporal_overlap = 64;
    if (!step.resize_method) step.resize_method = "bilinear";
    if (step.hires_tiled_sampling === undefined) step.hires_tiled_sampling = false;
    if (!step.hires_tile_width) step.hires_tile_width = 512;
    if (!step.hires_tile_height) step.hires_tile_height = 512;
    if (step.hires_mask_blur === undefined) step.hires_mask_blur = 8;
    if (!step.hires_tile_padding) step.hires_tile_padding = 32;
    if (step.hires_force_uniform_tiles === undefined) step.hires_force_uniform_tiles = false;
    if (!step.seedvr2) step.seedvr2 = _defaultSeedVR2Options();
    if (!step.florence2) step.florence2 = _defaultFlorence2Options();
}

// HiRes model override (job level): run every HiRes pass through a different checkpoint (+ LoRA stack).
// "" / null mean "keep each image's own value". Old presets have no hires_model: they are disabled.
function _defaultHiresModel() {
    return { enabled: false, model: '', model_type: 'checkpoint', text_encoders: [], clip_type: '', gguf_options: null,
             vae: '', lora: 'None', sampler: '', scheduler: '', cfg: null, clip_skip: null, steps: null, source: '',
             edit_prompt: '' };
}

// Always a complete, detached hires_model object. Numbers stay as given (even a bad one) so validation can flag it.
function _normalizeHiresModel(h) {
    var d = _defaultHiresModel();
    if (!h || typeof h !== 'object' || Array.isArray(h)) return d;
    function str(v, fallback) { return (typeof v === 'string') ? v : fallback; }
    function numOrNull(v) {
        if (v === null || v === undefined) return null;
        if (typeof v === 'string' && v.trim() === '') return null;
        return v;
    }
    d.enabled = !!h.enabled;
    d.model = str(h.model, '');
    d.model_type = str(h.model_type, '') || 'checkpoint';
    d.text_encoders = Array.isArray(h.text_encoders) ? h.text_encoders.filter(function(t) { return typeof t === 'string' && t.trim(); }) : [];
    d.clip_type = str(h.clip_type, '');
    d.gguf_options = (h.gguf_options && typeof h.gguf_options === 'object' && !Array.isArray(h.gguf_options)) ? h.gguf_options : null;
    d.steps = numOrNull(h.steps);
    d.vae = str(h.vae, '');
    d.lora = str(h.lora, '').trim() === '' ? 'None' : h.lora;
    d.sampler = str(h.sampler, '');
    d.scheduler = str(h.scheduler, '');
    d.cfg = numOrNull(h.cfg);
    d.clip_skip = numOrNull(h.clip_skip);
    d.source = str(h.source, '');
    d.edit_prompt = str(h.edit_prompt, '');
    return d;
}

// Deep-cloned config with defaults for every pipeline/step. Never invents a pipeline or a step.
function normalizeUpscaleConfig(cfg) {
    var src = (cfg && typeof cfg === 'object') ? cfg : {};
    var out = {
        pipelines: [],
        hires_prompt_adjust: !!src.hires_prompt_adjust,
        hires_prompt_behavior: src.hires_prompt_behavior || 'append_end',
        hires_prompt_text: src.hires_prompt_text || '',
        hires_model: _normalizeHiresModel(src.hires_model)
    };
    (Array.isArray(src.pipelines) ? src.pipelines : []).forEach(function(p) {
        if (!p || typeof p !== 'object') return;
        var pipe = JSON.parse(JSON.stringify(p));
        if (pipe.active === undefined) pipe.active = true;
        if (!pipe.name) pipe.name = 'Pipeline';
        pipe.steps = Array.isArray(pipe.steps) ? pipe.steps.filter(function(s) { return s && typeof s === 'object'; }) : [];
        pipe.steps.forEach(_ensureUpscaleStepFields);
        out.pipelines.push(pipe);
    });
    return out;
}

// ---- validation -----------------------------------------------------------------------------
var _UPSCALE_MODES = ['hires_only', 'model_only', 'model_then_hires', 'seedvr2', 'florence2_hires'];
var _UPSCALE_NUM_RE = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

// Strict number: finite number or a plain decimal string; anything else -> null
function _upNum(v) {
    if (typeof v === 'number') return isFinite(v) ? v : null;
    if (typeof v === 'string') {
        var s = v.trim();
        return _UPSCALE_NUM_RE.test(s) ? parseFloat(s) : null;
    }
    return null;
}

// '1.5, 2' -> {parts, vals, bad}; empty entries are skipped like the runner does
function _upNumList(v) {
    var parts = String(v).split(',').map(function(p) { return p.trim(); }).filter(function(p) { return p; });
    var vals = [], bad = false;
    parts.forEach(function(p) { var n = _upNum(p); if (n === null) bad = true; else vals.push(n); });
    return { parts: parts, vals: vals, bad: bad };
}

function _upIsInt(n) { return n !== null && Math.floor(n) === n; }

var _HIRES_MODES = ['hires_only', 'model_then_hires', 'florence2_hires'];
var _HIRES_MODEL_TYPES = ['checkpoint', 'diffusion_model', 'gguf', 'minimax_h3_image'];
// reference-edit models build a new picture from the image (<Picture 1>) + an edit prompt (twin of upscale_runner)
var _REFERENCE_EDIT_TYPES = ['minimax_h3_image'];
var _REFERENCE_EDIT_MODES = ['hires_only', 'seedvr2'];

// "None"/"" or "name:m:c + name2:m" (strengths optional, numeric when present)
function _validLoraStack(s) {
    if (s === null || s === undefined) return true;
    if (typeof s !== 'string') return false;
    var t = s.trim();
    if (t === '' || t === 'None') return true;
    return t.split('+').every(function(part) {
        var bits = part.trim().split(':');
        if (bits.length > 3 || !bits[0].trim()) return false;
        for (var i = 1; i < bits.length; i++) { if (_upNum(bits[i]) === null) return false; }
        return true;
    });
}

// -> {ok, errors:[{path, field, msg}], warnings:[...]}. path is "p0.s1" (pipeline/step index) or "".
function validateUpscaleConfig(cfg, opts) {
    var available = (opts && opts.availableModels) || null;
    var errors = [], warnings = [];
    function err(path, field, msg) { errors.push({ path: path, field: field, msg: msg }); }
    function warn(path, field, msg) { warnings.push({ path: path, field: field, msg: msg }); }

    if (!cfg || typeof cfg !== 'object' || !Array.isArray(cfg.pipelines)) {
        err('', 'pipelines', 'Config has no pipelines');
        return { ok: false, errors: errors, warnings: warnings };
    }
    var c = normalizeUpscaleConfig(cfg);
    // indexes refer to the ORIGINAL arrays (normalize drops only non-object entries)
    var anyActive = false;
    c.pipelines.forEach(function(pipe, pi) {
        if (pipe.active === false) return;
        pipe.steps.forEach(function(step, si) {
            if (step.active === false) return;
            anyActive = true;
            var path = 'p' + pi + '.s' + si;
            var mode = step.mode;
            if (_UPSCALE_MODES.indexOf(mode) < 0) { err(path, 'mode', "Unknown mode '" + mode + "'"); return; }
            var hires = mode === 'hires_only' || mode === 'model_then_hires';
            var f2 = mode === 'florence2_hires';
            var model = mode === 'model_only' || mode === 'model_then_hires';
            var n, nl;

            var rn = _upNum(step.repeat);
            if (rn === null || !_upIsInt(rn) || rn < 1 || rn > 20) err(path, 'repeat', 'Repeat must be a whole number from 1 to 20');

            if (hires) {
                nl = _upNumList(step.upscale_ratios);
                if (!nl.parts.length) err(path, 'upscale_ratios', 'Enter at least one ratio, e.g. 1.5, 2');
                else if (nl.bad) err(path, 'upscale_ratios', 'Ratios must be numbers separated by commas');
                else if (nl.vals.some(function(v) { return v <= 0 || v > 8; })) err(path, 'upscale_ratios', 'Each ratio must be above 0 and at most 8');
            }
            if (hires || f2) {
                nl = _upNumList(step.hires_denoise);
                if (!nl.parts.length) err(path, 'hires_denoise', 'Enter at least one denoise value, e.g. 0.3');
                else if (nl.bad) err(path, 'hires_denoise', 'Denoise must be numbers separated by commas');
                else if (nl.vals.some(function(v) { return v < 0 || v > 1; })) err(path, 'hires_denoise', 'Each denoise value must be between 0 and 1');
                else if (f2 && nl.vals.length > 1) warn(path, 'hires_denoise', 'Florence2 uses only the first denoise value');
                var hn = _upNum(step.hires_steps);
                if (hn === null || !_upIsInt(hn) || hn < 0 || hn > 150) err(path, 'hires_steps', 'HiRes steps must be a whole number from 0 to 150');
            }
            if (hires && step.hires_tiled_sampling) {
                [['hires_tile_width', 'Tile width'], ['hires_tile_height', 'Tile height']].forEach(function(kl) {
                    n = _upNum(step[kl[0]]);
                    if (n === null || n < 64 || n % 8 !== 0) err(path, kl[0], kl[1] + ' must be a multiple of 8 and at least 64');
                });
            }
            if (hires && step.tiled_vae) {
                n = _upNum(step.tile_size);
                if (n === null || n < 128) err(path, 'tile_size', 'VAE tile size must be at least 128');
            }
            if (model) {
                var ms = Array.isArray(step.upscale_models) ? step.upscale_models.filter(function(m) { return m; }) : [];
                if (!ms.length) err(path, 'upscale_models', 'Select at least one upscale model');
                else if (available) {
                    ms.forEach(function(m) {
                        if (available.indexOf(m) < 0) warn(path, 'upscale_models', "Model '" + m + "' is not installed on this machine");
                    });
                }
            }
            if (mode === 'model_only') {
                n = _upNum(step.upscale_size);
                if (n === null || n <= 0) err(path, 'upscale_size', 'Size multiplier must be a number above 0');
            }
            if (mode === 'seedvr2') {
                var sv = (step.seedvr2 && typeof step.seedvr2 === 'object') ? step.seedvr2 : {};
                if (!String(sv.dit_model || '').trim()) err(path, 'dit_model', 'Choose a SeedVR2 DiT model');
                if (sv.resolution !== undefined && sv.resolution !== null) {
                    n = _upNum(sv.resolution);
                    if (n === null || n < 16) err(path, 'resolution', 'SeedVR2 resolution must be at least 16');
                }
            }
            if (f2) {
                var fl = (step.florence2 && typeof step.florence2 === 'object') ? step.florence2 : {};
                if (!String(fl.text_input || '').trim()) err(path, 'text_input', 'Say what Florence2 should detect (e.g. face)');
            }
        });
    });
    if (!anyActive) err('', 'pipelines', 'Turn on at least one pipeline that has an active step');
    // HiRes model override (twin of upscale_runner._validate_upscale). Switched off, its values do not
    // matter: a stray number in an old preset must not block a run whose section is hidden.
    var hm = c.hires_model;
    if (hm.enabled) {
        if (!String(hm.model || '').trim()) err('', 'hires_model.model', 'Choose a checkpoint for the HiRes model');
        if (hm.cfg !== null) {
            var hc = _upNum(hm.cfg);
            if (hc === null || hc < 0 || hc > 100) err('', 'hires_model.cfg', 'HiRes CFG must be a number from 0 to 100');
        }
        if (hm.clip_skip !== null) {
            var hk = _upNum(hm.clip_skip);
            if (hk === null || !_upIsInt(hk) || hk < -24 || hk > 24) err('', 'hires_model.clip_skip', 'HiRes clip skip must be a whole number from -24 to 24');
        }
        if (!_validLoraStack(hm.lora)) err('', 'hires_model.lora', 'LoRA stack must be name:model:clip entries joined with +');
        var mt = hm.model_type || 'checkpoint';
        if (_HIRES_MODEL_TYPES.indexOf(mt) < 0) err('', 'hires_model.model_type', "Unknown model type '" + mt + "'");
        else if (mt !== 'checkpoint') {
            if (!hm.text_encoders.length) err('', 'hires_model.text_encoders', 'Choose the text encoder(s) for this diffusion model');
            if (/^(|default|none)$/i.test(String(hm.vae || '').trim())) err('', 'hires_model.vae', 'A diffusion model has no bundled VAE: pick one');
        }
        if (hm.steps !== null) {
            var hst = _upNum(hm.steps);
            if (hst === null || !_upIsInt(hst) || hst < 1 || hst > 150) err('', 'hires_model.steps', 'HiRes steps must be a whole number from 1 to 150');
        }
        if (_REFERENCE_EDIT_TYPES.indexOf(mt) >= 0) {
            if (!String(hm.edit_prompt || '').trim()) err('', 'hires_model.edit_prompt', 'Write the edit prompt (the image is <Picture 1>)');
            c.pipelines.forEach(function(pipe, pi) {
                if (pipe.active === false) return;
                pipe.steps.forEach(function(s, si) {
                    if (s.active === false) return;
                    if (_REFERENCE_EDIT_MODES.indexOf(s.mode || 'hires_only') < 0) {
                        err('p' + pi + '.s' + si, 'mode', 'An H3 Image edit model runs HiRes only (or SeedVR2) steps');
                    }
                });
            });
        }
        var anyHires = c.pipelines.some(function(pipe) {
            return pipe.active !== false && pipe.steps.some(function(s) {
                return s.active !== false && _HIRES_MODES.indexOf(s.mode) >= 0;
            });
        });
        if (!anyHires) warn('', 'hires_model.enabled', 'HiRes model is set but no step runs a HiRes pass');
    }
    if (c.hires_prompt_adjust && !String(c.hires_prompt_text || '').trim()) {
        warn('', 'hires_prompt_text', 'Prompt adjustment is on but the HiRes prompt is empty');
    }
    // UI-only hint (not mirrored server side): the runner saves ONE result per pipeline, so several
    // ratio/denoise/model values in the LAST step feed each other and only the last combination is kept.
    c.pipelines.forEach(function(pipe, pi) {
        if (pipe.active === false) return;
        var last = _lastActiveStep(pipe);
        if (last && _stepCombos(last.step) > 1) {
            warn('p' + pi + '.s' + last.index, 'combos', 'Several values in the final step: only the last combination is saved');
        }
    });
    return { ok: errors.length === 0, errors: errors, warnings: warnings };
}

// ---- editing helpers --------------------------------------------------------------------------
// Move arr[from] to index `to` in place (steps or pipelines); out-of-range is a no-op. Returns arr.
function moveItem(arr, from, to) {
    if (!Array.isArray(arr)) return arr;
    if (from === to || from < 0 || to < 0 || from >= arr.length || to >= arr.length) return arr;
    var it = arr.splice(from, 1)[0];
    arr.splice(to, 0, it);
    return arr;
}

function _stableStringify(v) {
    if (v === null || typeof v !== 'object') return JSON.stringify(v);
    if (Array.isArray(v)) return '[' + v.map(_stableStringify).join(',') + ']';
    return '{' + Object.keys(v).sort().map(function(k) { return JSON.stringify(k) + ':' + _stableStringify(v[k]); }).join(',') + '}';
}

// Equal after normalisation, independent of key order
function configsEqual(a, b) {
    return _stableStringify(normalizeUpscaleConfig(a)) === _stableStringify(normalizeUpscaleConfig(b));
}

// The shape stored in /configbuilder/upscale_presets (same as the Builder's presets)
function presetFromConfig(name, cfg) {
    var n = normalizeUpscaleConfig(cfg);
    return {
        name: name,
        pipelines: n.pipelines,
        hires_prompt_adjust: n.hires_prompt_adjust,
        hires_prompt_behavior: n.hires_prompt_behavior,
        hires_prompt_text: n.hires_prompt_text,
        hires_model: n.hires_model
    };
}

// ---- HiRes model labels (pure; the modal and its picker use these) -----------------------------------
// "diffusion_model" -> "diffusion model", "gguf" -> "GGUF", checkpoint -> ""
function hiresModelTypeLabel(t) {
    if (t === 'diffusion_model') return 'diffusion model';
    if (t === 'gguf') return 'GGUF';
    if (t === 'minimax_h3_image') return 'H3 Image edit';
    return '';
}

// "XL/dreamshaper_v8.safetensors" -> "dreamshaper_v8"
function hiresModelShortName(name) {
    var s = String(name == null ? '' : name).split(/[\\/]/).pop();
    return s.replace(/\.(safetensors|ckpt|pt|pth|gguf|bin)$/i, '');
}

// "a/detail.safetensors:0.8:0.8 + b.safetensors:1:0.5" -> "detail:0.8 + b:1:0.5"; "None"/"" -> ""
function hiresLoraShort(stack) {
    var t = String(stack == null ? '' : stack).trim();
    if (!t || t === 'None') return '';
    return t.split('+').map(function(part) {
        var bits = part.trim().split(':');
        var out = hiresModelShortName(bits[0].trim());
        if (bits.length > 1) out += ':' + bits[1].trim();
        if (bits.length > 2 && bits[2].trim() !== bits[1].trim()) out += ':' + bits[2].trim();
        return out;
    }).filter(function(x) { return x; }).join(' + ');
}

// "euler_ancestral · normal · 30 steps · cfg 5 · clip -2" (missing parts are left out)
function hiresSettingsLine(setup) {
    var s = setup || {};
    var parts = [];
    function has(v) { return v !== null && v !== undefined && String(v) !== ''; }
    if (has(s.sampler)) parts.push(String(s.sampler));
    if (has(s.scheduler)) parts.push(String(s.scheduler));
    if (has(s.steps)) parts.push(s.steps + ' steps');
    if (has(s.cfg)) parts.push('cfg ' + s.cfg);
    if (has(s.clip_skip)) parts.push('clip ' + s.clip_skip);
    return parts.join(' · ');
}

// A picker setup row -> hires_model (enabled). A VAE that is not a real file name stays "" (session default).
function hiresModelFromSetup(setup, runName) {
    var s = setup || {};
    var h = _defaultHiresModel();
    var vae = String(s.vae == null ? '' : s.vae).trim();
    var lora = String(s.lora == null ? '' : s.lora).trim();
    h.enabled = true;
    h.model = String(s.model || '');
    h.model_type = (typeof s.model_type === 'string' && s.model_type) ? s.model_type : 'checkpoint';
    h.text_encoders = Array.isArray(s.text_encoders) ? s.text_encoders.filter(function(t) { return typeof t === 'string' && t; }) : [];
    h.clip_type = typeof s.clip_type === 'string' ? s.clip_type : '';
    h.steps = (s.steps === null || s.steps === undefined || s.steps === '' || isNaN(Number(s.steps)) || Number(s.steps) < 1) ? null : Number(s.steps);
    h.lora = (lora === '' ? 'None' : lora);
    h.vae = (vae === '' || /^(default|none)$/i.test(vae)) ? '' : vae;
    h.sampler = s.sampler ? String(s.sampler) : '';
    h.scheduler = s.scheduler ? String(s.scheduler) : '';
    h.cfg = (s.cfg === null || s.cfg === undefined || s.cfg === '' || isNaN(Number(s.cfg))) ? null : Number(s.cfg);
    h.clip_skip = (s.clip_skip === null || s.clip_skip === undefined || s.clip_skip === '' || isNaN(Number(s.clip_skip))) ? null : Number(s.clip_skip);
    h.source = (runName ? runName + ' · ' : '') + hiresModelShortName(h.model);
    return h;
}

// Runs for the picker: filter by name (case-insensitive substring), current session first, rest as given
function hiresRunsForPicker(sessions, currentName, filter) {
    var list = Array.isArray(sessions) ? sessions.filter(function(s) { return s && typeof s.name === 'string'; }) : [];
    var f = String(filter || '').trim().toLowerCase();
    if (f) list = list.filter(function(s) { return s.name.toLowerCase().indexOf(f) >= 0; });
    var cur = [], rest = [];
    list.forEach(function(s) { (s.name === currentName ? cur : rest).push(s); });
    return cur.concat(rest);
}

// ---- output counting (mirrors upscale_runner._upscale_one_item) ------------------------------------
function _lastActiveStep(pipe) {
    var last = null;
    (pipe.steps || []).forEach(function(s, i) { if (s && s.active !== false) last = { step: s, index: i }; });
    return last;
}

// Number of ratio x denoise x model combinations a single step runs
function _stepCombos(step) {
    var mode = step.mode || 'hires_only';
    if (mode === 'seedvr2' || mode === 'florence2_hires') return 1;
    var ratios = Math.max(1, _upNumList(step.upscale_ratios || '1.5').parts.length);
    var denoises = Math.max(1, _upNumList(step.hires_denoise || '0.3').parts.length);
    var models = Math.max(1, (step.upscale_models || []).filter(function(m) { return m; }).length);
    if (mode === 'hires_only') return ratios * denoises;
    if (mode === 'model_only') return models;
    return models * ratios * denoises;
}

// {perImage, perPipeline:[{index, name, outputs, combos}]}. The runner writes one manifest entry per
// active pipeline (the final step's last combination); `combos` is how many combinations that step runs.
// Chained steps multiply the work, not the outputs.
function countUpscaleOutputs(cfg) {
    var c = normalizeUpscaleConfig(cfg);
    var per = [];
    c.pipelines.forEach(function(pipe, i) {
        if (pipe.active === false) return;
        var last = _lastActiveStep(pipe);
        if (!last) return;
        per.push({ index: i, name: pipe.name, outputs: 1, combos: _stepCombos(last.step) });
    });
    return { perImage: per.reduce(function(a, p) { return a + p.outputs; }, 0), perPipeline: per };
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        _defaultFlorence2Options: _defaultFlorence2Options, _defaultSeedVR2Options: _defaultSeedVR2Options,
        _defaultUpscaleStep: _defaultUpscaleStep, _ensureUpscaleStepFields: _ensureUpscaleStepFields,
        normalizeUpscaleConfig: normalizeUpscaleConfig, validateUpscaleConfig: validateUpscaleConfig,
        moveItem: moveItem, configsEqual: configsEqual, presetFromConfig: presetFromConfig,
        countUpscaleOutputs: countUpscaleOutputs,
        _defaultHiresModel: _defaultHiresModel, hiresModelShortName: hiresModelShortName,
        hiresLoraShort: hiresLoraShort, hiresSettingsLine: hiresSettingsLine,
        hiresModelFromSetup: hiresModelFromSetup, hiresRunsForPicker: hiresRunsForPicker,
        hiresModelTypeLabel: hiresModelTypeLabel
    };
}
