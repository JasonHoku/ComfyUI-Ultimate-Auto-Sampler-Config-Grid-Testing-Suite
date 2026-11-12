'use strict';
// HiRes model override (Dashboard upscale): the pure helpers in logic_upscale_edit.js.
const test = require('node:test');
const assert = require('node:assert');
const E = require('../../resources/logic_upscale_edit.js');

const HIRES_STEP = { mode: 'hires_only' };
function cfgWith(hm, steps) {
    return { pipelines: [{ name: 'P', steps: steps || [HIRES_STEP] }], hires_model: hm };
}
function fields(r) { return r.errors.map(e => e.field).sort(); }

test('normalize: a missing / partial / garbage hires_model becomes the disabled defaults', () => {
    const def = { enabled: false, model: '', model_type: 'checkpoint', text_encoders: [], clip_type: '', gguf_options: null,
                  vae: '', lora: 'None', sampler: '', scheduler: '', cfg: null, clip_skip: null, steps: null, source: '',
                  edit_prompt: '' };
    assert.deepStrictEqual(E.normalizeUpscaleConfig({ pipelines: [] }).hires_model, def);
    assert.deepStrictEqual(E.normalizeUpscaleConfig(null).hires_model, def);
    assert.deepStrictEqual(E.normalizeUpscaleConfig({ hires_model: 'nope' }).hires_model, def);
    assert.deepStrictEqual(E.normalizeUpscaleConfig({ hires_model: [1] }).hires_model, def);
    const n = E.normalizeUpscaleConfig({ hires_model: { enabled: 1, model: 'a.safetensors', cfg: '', clip_skip: 0, lora: '  ' } }).hires_model;
    assert.strictEqual(n.enabled, true);
    assert.strictEqual(n.model, 'a.safetensors');
    assert.strictEqual(n.cfg, null);          // blank = the image's own
    assert.strictEqual(n.clip_skip, 0);       // 0 is a real value ("none"), not blank
    assert.strictEqual(n.lora, 'None');
    assert.deepStrictEqual(E._defaultHiresModel(), def);
});

test('normalize: hires_model is detached from the input', () => {
    const src = { hires_model: { enabled: true, model: 'a' } };
    const n = E.normalizeUpscaleConfig(src);
    n.hires_model.model = 'b';
    assert.strictEqual(src.hires_model.model, 'a');
});

test('validate: enabled with no checkpoint is an error on hires_model.model; disabled never is', () => {
    let r = E.validateUpscaleConfig(cfgWith({ enabled: true, model: '  ' }));
    assert.strictEqual(r.ok, false);
    assert.deepStrictEqual(r.errors.map(e => [e.path, e.field, e.msg]), [['', 'hires_model.model', 'Choose a checkpoint for the HiRes model']]);
    assert.strictEqual(E.validateUpscaleConfig(cfgWith({ enabled: false, model: '' })).ok, true);
    assert.strictEqual(E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'a.safetensors' })).ok, true);
});

test('validate: a legacy config without hires_model is fine and silent', () => {
    const r = E.validateUpscaleConfig({ pipelines: [{ steps: [{}] }] });
    assert.strictEqual(r.ok, true);
    assert.ok(!r.warnings.some(w => w.field.indexOf('hires_model') === 0));
    assert.strictEqual(E.validateUpscaleConfig({ pipelines: [{ steps: [{}] }], hires_model: 'garbage' }).ok, true);
});

test('validate: switched off, stray values are ignored; on, they are all flagged', () => {
    const off = E.validateUpscaleConfig(cfgWith({ enabled: false, model: '', cfg: 'abc', clip_skip: 99, lora: 'a:1:1:1' }, [{ mode: 'model_only', upscale_models: ['4x.pth'] }]));
    assert.strictEqual(off.ok, true);
    assert.deepStrictEqual(off.warnings.filter(w => w.field.indexOf('hires_model') === 0), []);
    const on = E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', cfg: 'abc', clip_skip: 99, lora: 'a:1:1:1' }));
    assert.deepStrictEqual(fields(on), ['hires_model.cfg', 'hires_model.clip_skip', 'hires_model.lora']);
});

test('validate: cfg must be 0..100 or blank', () => {
    const ok = [null, '', 0, 5.5, '7', 100];
    ok.forEach(v => assert.strictEqual(E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', cfg: v })).ok, true, String(v)));
    [-1, 100.5, 'abc', 'NaN', {}].forEach(v => {
        const r = E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', cfg: v }));
        assert.deepStrictEqual(fields(r), ['hires_model.cfg'], String(v));
        assert.strictEqual(r.errors[0].msg, 'HiRes CFG must be a number from 0 to 100');
    });
});

test('validate: clip skip must be a whole number -24..24 or blank (0 is allowed)', () => {
    [null, '', 0, -2, '3', 24, -24].forEach(v =>
        assert.strictEqual(E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', clip_skip: v })).ok, true, String(v)));
    [1.5, 25, -25, 'x'].forEach(v => {
        const r = E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', clip_skip: v }));
        assert.deepStrictEqual(fields(r), ['hires_model.clip_skip'], String(v));
        assert.strictEqual(r.errors[0].msg, 'HiRes clip skip must be a whole number from -24 to 24');
    });
});

test('validate: LoRA stack forms', () => {
    ['None', '', 'a.safetensors', 'a.safetensors:0.8', 'a.safetensors:0.8:0.6', 'sub/a.safetensors:1:1 + b.safetensors:-0.5:1',
        'a:1.0:1.0+b'].forEach(v =>
        assert.strictEqual(E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', lora: v })).ok, true, v));
    ['a:x', 'a:1:2:3', ':1:1', 'a + ', '+', 'a:1:'].forEach(v => {
        const r = E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', lora: v }));
        assert.deepStrictEqual(fields(r), ['hires_model.lora'], v);
        assert.strictEqual(r.errors[0].msg, 'LoRA stack must be name:model:clip entries joined with +');
    });
});

test('validate: sampler / scheduler / vae are free strings (no list check)', () => {
    const r = E.validateUpscaleConfig(cfgWith({ enabled: true, model: 'm', sampler: 'not_a_sampler', scheduler: 'zzz', vae: 'x.vae' }));
    assert.strictEqual(r.ok, true);
    assert.strictEqual(r.warnings.length, 0);
});

test('validate: warns when enabled but no active step in an active pipeline has a HiRes pass', () => {
    const warnText = 'HiRes model is set but no step runs a HiRes pass';
    const hm = { enabled: true, model: 'm' };
    const has = r => r.warnings.some(w => w.msg === warnText && w.path === '' && w.field === 'hires_model.enabled');
    assert.ok(has(E.validateUpscaleConfig(cfgWith(hm, [{ mode: 'model_only', upscale_models: ['u.pth'] }]))));
    assert.ok(has(E.validateUpscaleConfig(cfgWith(hm, [{ mode: 'seedvr2' }]))));
    assert.ok(has(E.validateUpscaleConfig(cfgWith(hm, [{ mode: 'hires_only', active: false }, { mode: 'seedvr2' }]))));
    assert.ok(has(E.validateUpscaleConfig({ pipelines: [{ active: false, steps: [HIRES_STEP] }, { steps: [{ mode: 'seedvr2' }] }], hires_model: hm })));
    ['hires_only', 'model_then_hires', 'florence2_hires'].forEach(mode => {
        const step = { mode, upscale_models: ['u.pth'], florence2: { text_input: 'face' } };
        assert.ok(!has(E.validateUpscaleConfig(cfgWith(hm, [step]))), mode);
    });
    assert.ok(!has(E.validateUpscaleConfig(cfgWith({ enabled: false, model: 'm' }, [{ mode: 'seedvr2' }]))));   // off: nothing to warn
    assert.strictEqual(E.validateUpscaleConfig(cfgWith(hm, [{ mode: 'seedvr2' }])).ok, true);                  // a warning, not an error
});

test('presetFromConfig carries hires_model (normalised) and configsEqual sees it', () => {
    const cfg = cfgWith({ enabled: true, model: 'a.safetensors', lora: 'l:1:1', sampler: 'euler', cfg: 5, clip_skip: -2, source: 'run · a' });
    const p = E.presetFromConfig('Mine', cfg);
    assert.deepStrictEqual(Object.keys(p).sort(), ['hires_model', 'hires_prompt_adjust', 'hires_prompt_behavior', 'hires_prompt_text', 'name', 'pipelines']);
    assert.strictEqual(p.hires_model.model, 'a.safetensors');
    assert.strictEqual(p.hires_model.cfg, 5);
    assert.strictEqual(p.hires_model.vae, '');
    // a preset round trip is lossless
    assert.ok(E.configsEqual(cfg, p));
    assert.ok(E.configsEqual(p, JSON.parse(JSON.stringify(p))));

    const other = JSON.parse(JSON.stringify(cfg));
    other.hires_model.cfg = 6;
    assert.ok(!E.configsEqual(cfg, other));
    const off = JSON.parse(JSON.stringify(cfg));
    off.hires_model.enabled = false;
    assert.ok(!E.configsEqual(cfg, off));
    // an old preset (no key) equals an explicit disabled default
    assert.ok(E.configsEqual({ pipelines: [{ name: 'P', steps: [{}] }] }, { pipelines: [{ name: 'P', steps: [{}] }], hires_model: E._defaultHiresModel() }));
});

test('hiresModelShortName: basename without a model extension', () => {
    assert.strictEqual(E.hiresModelShortName('XL/Sub\\dreamshaper_v8.safetensors'), 'dreamshaper_v8');
    assert.strictEqual(E.hiresModelShortName('plain.ckpt'), 'plain');
    assert.strictEqual(E.hiresModelShortName('model.v2.safetensors'), 'model.v2');
    assert.strictEqual(E.hiresModelShortName('noext'), 'noext');
    assert.strictEqual(E.hiresModelShortName(null), '');
});

test('hiresLoraShort: short names with strengths, "None" is empty', () => {
    assert.strictEqual(E.hiresLoraShort('None'), '');
    assert.strictEqual(E.hiresLoraShort(''), '');
    assert.strictEqual(E.hiresLoraShort(undefined), '');
    assert.strictEqual(E.hiresLoraShort('a/detail.safetensors:0.8:0.8 + b.safetensors:1:0.5'), 'detail:0.8 + b:1:0.5');
    assert.strictEqual(E.hiresLoraShort('only.safetensors'), 'only');
});

test('hiresSettingsLine: sampler · scheduler · N steps · cfg C · clip K', () => {
    assert.strictEqual(E.hiresSettingsLine({ sampler: 'euler_ancestral', scheduler: 'normal', steps: 30, cfg: 5, clip_skip: -2 }),
        'euler_ancestral · normal · 30 steps · cfg 5 · clip -2');
    assert.strictEqual(E.hiresSettingsLine({ sampler: 'euler', steps: 20 }), 'euler · 20 steps');
    assert.strictEqual(E.hiresSettingsLine({ clip_skip: 0 }), 'clip 0');
    assert.strictEqual(E.hiresSettingsLine(null), '');
});

test('hiresModelFromSetup: fills every field, enables, builds the source label', () => {
    const h = E.hiresModelFromSetup({ model: 'XL/dmd.safetensors', lora: 'a:0.8:0.8', vae: 'sdxl.vae.safetensors', sampler: 'euler', scheduler: 'karras', cfg: 5.5, clip_skip: -2 }, 'Run A');
    assert.deepStrictEqual(h, { enabled: true, model: 'XL/dmd.safetensors', model_type: 'checkpoint', text_encoders: [], clip_type: '',
        gguf_options: null, vae: 'sdxl.vae.safetensors', lora: 'a:0.8:0.8',
        sampler: 'euler', scheduler: 'karras', cfg: 5.5, clip_skip: -2, steps: null, source: 'Run A · dmd', edit_prompt: '' });
    const f = E.hiresModelFromSetup({ model: 'MOSS/x.safetensors', model_type: 'diffusion_model', text_encoders: ['qwen.safetensors'],
        clip_type: 'moss_image', vae: 'flux2-vae.safetensors', lora: 'None', sampler: 'er_sde', scheduler: 'beta', steps: 10, cfg: 1.0, clip_skip: 0 }, 'MOSS');
    assert.strictEqual(f.model_type, 'diffusion_model');
    assert.deepStrictEqual(f.text_encoders, ['qwen.safetensors']);
    assert.strictEqual(f.clip_type, 'moss_image');
    assert.strictEqual(f.steps, 10);
    assert.strictEqual(E.validateUpscaleConfig(cfgWith(f)).ok, true);
    // a diffusion model needs its text encoders and a VAE
    const bad = E.validateUpscaleConfig(cfgWith(Object.assign({}, f, { text_encoders: [], vae: 'Default' })));
    assert.deepStrictEqual(fields(bad), ['hires_model.text_encoders', 'hires_model.vae']);
    assert.deepStrictEqual(fields(E.validateUpscaleConfig(cfgWith(Object.assign({}, f, { steps: 0 })))), ['hires_model.steps']);
    const d = E.hiresModelFromSetup({ model: 'm.safetensors', lora: 'None', vae: 'Default', cfg: 'oops' }, '');
    assert.strictEqual(d.vae, '');           // "Default" is not a file name
    assert.strictEqual(d.cfg, null);
    assert.strictEqual(d.clip_skip, null);
    assert.strictEqual(d.source, 'm');
    assert.strictEqual(E.validateUpscaleConfig(cfgWith(d)).ok, true);
});

test('hiresRunsForPicker: filter, current session first, the rest keep their order', () => {
    const s = [{ name: 'newest' }, { name: 'mid-Sexy' }, { name: 'cur' }, { name: 'old sexy' }, null, { nope: 1 }];
    assert.deepStrictEqual(E.hiresRunsForPicker(s, 'cur', '').map(x => x.name), ['cur', 'newest', 'mid-Sexy', 'old sexy']);
    assert.deepStrictEqual(E.hiresRunsForPicker(s, 'cur', ' SEXY ').map(x => x.name), ['mid-Sexy', 'old sexy']);
    assert.deepStrictEqual(E.hiresRunsForPicker(s, 'old sexy', 'sexy').map(x => x.name), ['old sexy', 'mid-Sexy']);
    assert.deepStrictEqual(E.hiresRunsForPicker(null, 'x', ''), []);
});

test('validate: an H3 Image edit model needs an edit prompt, encoders, a VAE and HiRes only / SeedVR2 steps', () => {
    const h3 = (kw) => Object.assign({ enabled: true, model: 'minimax_h3_image_pruned_bf16.safetensors', model_type: 'minimax_h3_image',
        text_encoders: ['minimax/qwen3vl.safetensors'], clip_type: 'minimax', vae: 'h3vae.safetensors', edit_prompt: 'sharpen <Picture 1>' }, kw || {});
    assert.strictEqual(E.validateUpscaleConfig(cfgWith(h3())).ok, true);
    assert.deepStrictEqual(fields(E.validateUpscaleConfig(cfgWith(h3({ edit_prompt: ' ' })))), ['hires_model.edit_prompt']);
    assert.deepStrictEqual(fields(E.validateUpscaleConfig(cfgWith(h3({ vae: 'Default' })))), ['hires_model.vae']);
    assert.deepStrictEqual(fields(E.validateUpscaleConfig(cfgWith(h3({ text_encoders: [] })))), ['hires_model.text_encoders']);
    const r = E.validateUpscaleConfig(cfgWith(h3(), [{ mode: 'hires_only' }, { mode: 'florence2_hires', florence2: { text_input: 'face' } }]));
    assert.deepStrictEqual(r.errors.map(e => [e.path, e.field]), [['p0.s1', 'mode']]);
    assert.strictEqual(E.validateUpscaleConfig(cfgWith(h3({ enabled: false, edit_prompt: '' }))).ok, true);
    assert.strictEqual(E.normalizeUpscaleConfig({ hires_model: h3() }).hires_model.edit_prompt, 'sharpen <Picture 1>');
    assert.strictEqual(E.hiresModelTypeLabel('minimax_h3_image'), 'H3 Image edit');
});

