/**
 * Config Builder "Load prompts" Module
 *
 * The "Load prompts" button of the Global Prompts section: pick a previous run (session) and load ONLY its
 * prompts into the Builder. Nothing else in the Builder state changes (config arrays, session name and
 * run settings stay as they are), which is the difference from the top bar's "Load Session".
 *
 * A run can hold several prompt sets ("sources"): the global prompts or per-config custom prompts its
 * configs recorded, the Generator node's own inputs, and the distinct prompts found on its images (the
 * only source for directory scans and old sessions). Python extracts them:
 * GET /configbuilder/session_prompts -> config_utils.session_prompt_sources. This module only lists runs
 * (GET /config_tester/list_sessions), shows one source as a checklist and writes the choice to
 * state.global_positive_groups / state.global_negative.
 *
 * ES module, imported by conf-builder-config-management.js. No ComfyUI frontend imports.
 */

import { countPromptCombinations, expandPromptPreview } from './conf-builder-utilities.js';

/** "Add" merges both sides as flat lists; beyond this many current combinations it refuses. */
export const LOAD_PROMPTS_ADD_LIMIT = 5000;
/** Prompt rows drawn at once; the filter box reaches the rest. */
const MAX_VISIBLE_ROWS = 300;
const STYLE_ID = "cb-lp-style";
const RESTART_HINT = "this ComfyUI has not loaded the server part of Load prompts yet. Restart ComfyUI to finish the update.";

// ---------------------------------------------------------------------------
// pure helpers (covered by tests/js/load-prompts.test.js)
// ---------------------------------------------------------------------------

/** The prompt groups a source loads as a whole: its recorded structure, or one group of its listed prompts. */
export function sourceGroups(source) {
    if (Array.isArray(source.positive_groups) && source.positive_groups.length) {
        return JSON.parse(JSON.stringify(source.positive_groups));
    }
    return [(source.prompts || []).map(p => p.text)];
}

/** Compact count for labels: 1,234 or 2.4e+12 for the huge products nested groups can reach. */
export function formatPromptCount(n) {
    const v = Number(n) || 0;
    return v >= 1e7 ? v.toExponential(1) : v.toLocaleString("en-US");
}

/** Title + detail line of one source of GET /configbuilder/session_prompts. */
export function describeSource(source) {
    const total = Number(source.total) || 0;
    const count = `${formatPromptCount(total)} prompt${total === 1 ? "" : "s"}`;
    const configs = Array.isArray(source.configs) ? source.configs : [];
    const names = Array.isArray(source.config_names) ? source.config_names : [];
    let where = "";
    if (names.length) where = names.slice(0, 3).join(", ") + (names.length > 3 ? ` +${names.length - 3} more` : "");
    else if (configs.length > 6) where = `${configs.length} configs`;
    else if (configs.length) where = `config${configs.length === 1 ? "" : "s"} ${configs.join(", ")}`;
    if (source.kind === "global") return { title: "Global prompts", detail: where ? `${count} · used by ${where}` : count };
    if (source.kind === "custom") return { title: "Custom prompts", detail: where ? `${count} · ${where}` : count };
    if (source.kind === "node") return { title: "Generator node inputs", detail: `${count} · typed on the Generator node` };
    return { title: "Prompts found on the images", detail: `${count} · one per distinct image prompt` };
}

/**
 * What state.global_positive_groups becomes when the picker's selection is loaded.
 *   currentGroups: the Builder's current global_positive_groups
 *   source:        one source of GET /configbuilder/session_prompts
 *   selected:      Set of indexes into source.prompts
 *   mode:          "replace" (default) or "add"
 * Returns { groups, count, added, kept, flattened } or { error }.
 *   replace + every listed prompt selected -> the source's own group structure, untouched
 *   replace + a partial selection          -> one group holding the selected prompts
 *   add                                    -> one group: the current prompts (expanded) then the new ones
 */
export function buildLoadedGroups(currentGroups, source, selected, mode) {
    const rows = Array.isArray(source && source.prompts) ? source.prompts : [];
    const picked = [];
    rows.forEach((p, i) => { if (selected.has(i)) picked.push(String(p.text)); });
    if (!picked.length) return { error: "Select at least one prompt." };

    const current = Array.isArray(currentGroups) ? currentGroups : [];
    let currentList = [];
    if (mode === "add" && current.length) {
        const n = countPromptCombinations(current);
        if (n > LOAD_PROMPTS_ADD_LIMIT) {
            return { error: `Your current prompts expand to ${formatPromptCount(n)} combinations, too many to merge into one list. Use Replace instead.` };
        }
        currentList = expandPromptPreview(current, LOAD_PROMPTS_ADD_LIMIT).filter(t => String(t).trim() !== "");
    }

    if (!currentList.length) {
        if (picked.length === rows.length) {
            // a recorded structure loads whole (its real total); a plain list loads exactly the rows listed
            const structured = Array.isArray(source.positive_groups) && source.positive_groups.length > 0;
            const count = structured ? (Number(source.total) || picked.length) : picked.length;
            return { groups: sourceGroups(source), count, added: picked.length, kept: 0, flattened: false };
        }
        return { groups: [picked], count: picked.length, added: picked.length, kept: 0, flattened: false };
    }

    const merged = [];
    const seen = new Set();
    for (const text of currentList) { if (!seen.has(text)) { seen.add(text); merged.push(text); } }
    const kept = merged.length;
    for (const text of picked) { if (!seen.has(text)) { seen.add(text); merged.push(text); } }
    // "flattened": the current prompts were several groups (a product), now written out as one list
    const flattened = !(current.length === 1 && Array.isArray(current[0]) && !current[0].some(Array.isArray));
    return { groups: [merged], count: merged.length, added: merged.length - kept, kept, flattened };
}

/** Case-insensitive "every word appears" filter used by both lists. */
export function matchesFilter(text, filter) {
    const words = String(filter || "").toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) return true;
    const hay = String(text || "").toLowerCase();
    return words.every(w => hay.includes(w));
}

// ---------------------------------------------------------------------------
// modal
// ---------------------------------------------------------------------------

function ensureStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
        .cb-lp-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.8); z-index: 100000; display: flex; align-items: center; justify-content: center; font-family: sans-serif; }
        .cb-lp-modal { background: #2a2a2a; border: 1px solid #00aa44; border-radius: 8px; width: min(1100px, 96vw); height: min(780px, 92vh); display: flex; flex-direction: column; color: #ddd; box-sizing: border-box; box-shadow: 0 10px 40px rgba(0,0,0,0.6); }
        .cb-lp-modal * { box-sizing: border-box; }
        .cb-lp-head { display: flex; align-items: center; gap: 10px; padding: 12px 16px; border-bottom: 1px solid #444; }
        .cb-lp-head h3 { margin: 0; font-size: 15px; color: #fff; flex: 1; font-weight: 600; }
        .cb-lp-sub { font-size: 11px; color: #999; font-weight: normal; margin-left: 8px; }
        .cb-lp-x { background: #cc3333; color: #fff; border: none; border-radius: 4px; width: 28px; height: 28px; font-size: 14px; cursor: pointer; }
        .cb-lp-x:hover { background: #dd4444; }
        .cb-lp-body { display: flex; gap: 12px; padding: 12px 16px; flex: 1; min-height: 0; }
        .cb-lp-runs { width: 300px; flex-shrink: 0; display: flex; flex-direction: column; gap: 8px; min-height: 0; }
        .cb-lp-detail { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 8px; min-height: 0; }
        .cb-lp-input { width: 100%; background: #151515; border: 1px solid #444; color: #eee; border-radius: 4px; padding: 7px 9px; font-size: 13px; }
        .cb-lp-input:focus { outline: none; border-color: #00aa44; }
        .cb-lp-list { flex: 1; min-height: 0; overflow-y: auto; background: #1e1e1e; border: 1px solid #3a3a3a; border-radius: 4px; }
        .cb-lp-run { display: block; width: 100%; text-align: left; background: transparent; border: none; border-bottom: 1px solid #2c2c2c; color: #ddd; padding: 7px 9px; cursor: pointer; font-size: 13px; }
        .cb-lp-run:hover { background: #2c2c2c; }
        .cb-lp-run.active { background: #00aa4426; box-shadow: inset 3px 0 0 #00aa44; }
        .cb-lp-run-name { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; }
        .cb-lp-run-meta { display: block; font-size: 11px; color: #999; margin-top: 2px; }
        .cb-lp-tag { display: inline-block; font-size: 10px; color: #88ccff; border: 1px solid #0066cc; border-radius: 3px; padding: 0 4px; margin-left: 6px; font-weight: normal; }
        .cb-lp-note { color: #999; font-size: 12px; padding: 14px; line-height: 1.5; }
        .cb-lp-note.error { color: #ff8080; }
        .cb-lp-sources { display: flex; flex-direction: column; gap: 4px; flex-shrink: 0; max-height: 132px; overflow-y: auto; }
        .cb-lp-source { display: flex; align-items: baseline; gap: 8px; padding: 6px 9px; border: 1px solid #3a3a3a; border-radius: 4px; background: #1e1e1e; cursor: pointer; font-size: 13px; }
        .cb-lp-source.active { border-color: #00aa44; background: #00aa441a; }
        .cb-lp-source input { margin: 0; align-self: center; }
        .cb-lp-source-title { font-weight: 600; color: #fff; white-space: nowrap; }
        .cb-lp-source-detail { color: #999; font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .cb-lp-tools { display: flex; align-items: center; gap: 6px; flex-shrink: 0; flex-wrap: wrap; }
        .cb-lp-tools .cb-lp-input { flex: 1; min-width: 140px; width: auto; }
        .cb-lp-mini { background: #3a3a3a; border: 1px solid #555; color: #ddd; border-radius: 4px; padding: 6px 9px; font-size: 12px; cursor: pointer; white-space: nowrap; }
        .cb-lp-mini:hover { background: #4a4a4a; }
        .cb-lp-count { font-size: 12px; color: #999; white-space: nowrap; }
        .cb-lp-hint { flex-shrink: 0; font-size: 11px; color: #d0a84a; line-height: 1.4; }
        .cb-lp-prompt { display: flex; align-items: flex-start; gap: 9px; padding: 7px 9px; border-bottom: 1px solid #2c2c2c; cursor: pointer; font-size: 12px; line-height: 1.45; }
        .cb-lp-prompt:hover { background: #262626; }
        .cb-lp-prompt input { margin: 2px 0 0 0; flex-shrink: 0; }
        .cb-lp-prompt-text { flex: 1; min-width: 0; color: #ddd; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; word-break: break-word; }
        .cb-lp-prompt:not(.on) .cb-lp-prompt-text { color: #777; }
        .cb-lp-badges { flex-shrink: 0; font-size: 11px; color: #999; white-space: nowrap; text-align: right; }
        .cb-lp-fav { color: #ffcc33; }
        .cb-lp-neg { flex-shrink: 0; background: #1e1e1e; border: 1px solid #3a3a3a; border-left: 3px solid #cc4444; border-radius: 4px; padding: 7px 9px; font-size: 12px; }
        .cb-lp-neg label { display: flex; align-items: center; gap: 7px; cursor: pointer; color: #ddd; }
        .cb-lp-neg-text { color: #999; margin-top: 4px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; word-break: break-word; }
        .cb-lp-foot { display: flex; align-items: center; gap: 14px; padding: 10px 16px; border-top: 1px solid #444; flex-wrap: wrap; }
        .cb-lp-mode { display: flex; gap: 12px; font-size: 13px; }
        .cb-lp-mode label { display: flex; align-items: center; gap: 5px; cursor: pointer; }
        .cb-lp-summary { flex: 1; min-width: 160px; font-size: 12px; color: #9c9; }
        .cb-lp-summary.error { color: #ff8080; }
        .cb-lp-btn { background: #4a4a4a; border: none; color: #e0e0e0; padding: 8px 14px; border-radius: 4px; cursor: pointer; font-size: 13px; white-space: nowrap; }
        .cb-lp-btn:hover { background: #5a5a5a; }
        .cb-lp-btn.primary { background: #00883a; color: #fff; font-weight: 600; }
        .cb-lp-btn.primary:hover { background: #00a046; }
        .cb-lp-btn:disabled { opacity: 0.45; cursor: not-allowed; }
        @media (max-width: 760px) {
            .cb-lp-body { flex-direction: column; }
            .cb-lp-runs { width: 100%; max-height: 34%; }
        }
    `;
    document.head.appendChild(style);
}

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
}

function runDate(mtime) {
    const ms = Number(mtime) * 1000;
    if (!Number.isFinite(ms) || ms <= 0) return "";
    return new Date(ms).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

async function fetchJson(url, notFoundText) {
    const resp = await fetch(url);
    let body = null;
    try { body = await resp.json(); } catch (e) { /* not JSON */ }
    if (!resp.ok) {
        if (resp.status === 404 && notFoundText) {
            // our route answers 404 with a JSON {error}. A bare 404 means the route itself is missing: the
            // node pack was updated (web files are live at once) but ComfyUI still runs the old Python.
            throw new Error(body && body.error ? notFoundText : RESTART_HINT);
        }
        throw new Error(body && body.error ? body.error : `HTTP ${resp.status}`);
    }
    return body;
}

/**
 * Open the picker. On "Load prompts" it writes node.state.global_positive_groups (and global_negative
 * when ticked), saves the state and re-renders the Builder. Returns the overlay element.
 */
export function openLoadPromptsModal(node) {
    ensureStyles();
    const existing = document.querySelector(".cb-lp-overlay");
    if (existing) { if (existing._cbLpClose) existing._cbLpClose(); else existing.remove(); }
    const opener = document.activeElement; // focus goes back here when the picker closes

    const ui = node.uiState || (node.uiState = {});
    const st = {
        sessions: null, sessionsError: null, runFilter: "",
        session: null, data: null, loading: false, error: null, seq: 0,
        sourceIdx: 0, selected: new Set(), promptFilter: "",
        mode: "replace", loadNegative: true, negativeTouched: false,
    };

    const overlay = el("div", "cb-lp-overlay");
    const modal = el("div", "cb-lp-modal");
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-label", "Load prompts from a previous run");
    overlay.appendChild(modal);

    const close = () => {
        document.removeEventListener("keydown", onKey, true);
        overlay.remove();
        if (opener && opener.isConnected && typeof opener.focus === "function") opener.focus();
    };
    overlay._cbLpClose = close;
    const onKey = (e) => {
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
    };
    document.addEventListener("keydown", onKey, true);
    overlay.addEventListener("keydown", (e) => {
        // keep typing in the picker away from the graph's own shortcuts (Delete, Ctrl+A, ...)
        e.stopPropagation();
        if (e.key !== "Tab") return;
        // and keep Tab inside the dialog instead of walking into the page behind it
        const stops = Array.from(modal.querySelectorAll("button, input, select, textarea"))
            .filter(n => !n.disabled && n.offsetParent !== null);
        if (!stops.length) return;
        const first = stops[0], last = stops[stops.length - 1];
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    });
    overlay.addEventListener("mousedown", (e) => { if (e.target === overlay) close(); });

    // ----- header
    const head = el("div", "cb-lp-head");
    const title = el("h3", null, "Load prompts from a previous run");
    title.appendChild(el("span", "cb-lp-sub", "Only the prompts change. Config arrays and settings stay as they are."));
    head.appendChild(title);
    const x = el("button", "cb-lp-x", "✖");
    x.title = "Close (Esc)";
    x.onclick = close;
    head.appendChild(x);
    modal.appendChild(head);

    // ----- body
    const body = el("div", "cb-lp-body");
    const runsCol = el("div", "cb-lp-runs");
    const runFilter = el("input", "cb-lp-input");
    runFilter.type = "search";
    runFilter.placeholder = "Filter runs…";
    runFilter.setAttribute("aria-label", "Filter runs");
    const runList = el("div", "cb-lp-list");
    runList.setAttribute("data-cb-lp", "runs");
    runsCol.appendChild(runFilter);
    runsCol.appendChild(runList);
    const detail = el("div", "cb-lp-detail");
    detail.setAttribute("data-cb-lp", "detail");
    body.appendChild(runsCol);
    body.appendChild(detail);
    modal.appendChild(body);

    // ----- footer
    const foot = el("div", "cb-lp-foot");
    const modeBox = el("div", "cb-lp-mode");
    const modeInputs = {};
    [["replace", "Replace current prompts", "The Global Prompts become exactly what is selected here."],
     ["add", "Add to current prompts", "Keeps the current Global Prompts and appends the selected ones (duplicates are skipped). Both sides end up in one list."]]
        .forEach(([value, label, tip]) => {
            const wrap = el("label");
            wrap.title = tip;
            const radio = el("input");
            radio.type = "radio";
            radio.name = "cb-lp-mode";
            radio.value = value;
            radio.checked = st.mode === value;
            radio.onchange = () => {
                st.mode = value;
                // adding to prompts you keep should not swap their negative unless you ask for it
                if (!st.negativeTouched) st.loadNegative = value === "replace";
                if (negativeCheck) negativeCheck.checked = st.loadNegative;
                renderFooter();
            };
            modeInputs[value] = radio;
            wrap.appendChild(radio);
            wrap.appendChild(document.createTextNode(label));
            modeBox.appendChild(wrap);
        });
    const summary = el("div", "cb-lp-summary");
    summary.setAttribute("data-cb-lp", "summary");
    const cancelBtn = el("button", "cb-lp-btn", "Cancel");
    cancelBtn.onclick = close;
    const loadBtn = el("button", "cb-lp-btn primary", "Load prompts");
    loadBtn.setAttribute("data-cb-lp", "load");
    foot.appendChild(modeBox);
    foot.appendChild(summary);
    foot.appendChild(cancelBtn);
    foot.appendChild(loadBtn);
    modal.appendChild(foot);

    let negativeCheck = null; // the "Also load the negative prompt" box of the source on screen, if any
    const currentSource = () => (st.data && st.data.sources && st.data.sources[st.sourceIdx]) || null;
    const outcome = () => {
        const source = currentSource();
        return source ? buildLoadedGroups(node.state.global_positive_groups, source, st.selected, st.mode) : null;
    };

    // ----- runs list
    function renderRuns() {
        runList.innerHTML = "";
        if (st.sessionsError) { runList.appendChild(el("div", "cb-lp-note error", `Could not list the runs: ${st.sessionsError}`)); return; }
        if (!st.sessions) { runList.appendChild(el("div", "cb-lp-note", "Loading runs…")); return; }
        const shown = st.sessions.filter(s => matchesFilter(s.name, st.runFilter));
        if (!shown.length) {
            runList.appendChild(el("div", "cb-lp-note", st.sessions.length ? "No run matches the filter." : "No runs yet. Prompts can be loaded once a run has been generated."));
            return;
        }
        shown.forEach(s => {
            const row = el("button", "cb-lp-run" + (s.name === st.session ? " active" : ""));
            row.type = "button";
            row.title = s.name;
            const name = el("span", "cb-lp-run-name", s.name);
            if (s.name === node.state.session_name) name.appendChild(el("span", "cb-lp-tag", "current"));
            row.appendChild(name);
            const n = Number(s.item_count) || 0;
            const date = runDate(s.mtime);
            row.appendChild(el("span", "cb-lp-run-meta", `${n.toLocaleString("en-US")} image${n === 1 ? "" : "s"}${date ? " · " + date : ""}`));
            row.onclick = () => selectRun(s.name);
            runList.appendChild(row);
        });
    }

    async function selectRun(name) {
        const seq = ++st.seq;
        st.session = name;
        st.data = null;
        st.error = null;
        st.loading = true;
        ui.loadPromptsLastRun = name;
        renderRuns();
        renderDetail();
        try {
            const data = await fetchJson(`/configbuilder/session_prompts?session=${encodeURIComponent(name)}`,
                "this run no longer exists.");
            if (seq !== st.seq) return;
            st.data = data && Array.isArray(data.sources) ? data : { sources: [] };
            chooseSource(0);
        } catch (e) {
            if (seq !== st.seq) return;
            st.error = e.message || String(e);
        }
        st.loading = false;
        renderDetail();
    }

    function chooseSource(idx) {
        st.sourceIdx = idx;
        st.promptFilter = "";
        const source = currentSource();
        st.selected = new Set(source ? source.prompts.map((_, i) => i) : []);
    }

    // ----- detail (sources, checklist, negative)
    function renderDetail() {
        detail.innerHTML = "";
        negativeCheck = null;
        if (!st.session) {
            detail.appendChild(el("div", "cb-lp-note", "Pick a run on the left to see the prompts it used."));
        } else if (st.loading) {
            detail.appendChild(el("div", "cb-lp-note", `Reading the prompts of “${st.session}”…`));
        } else if (st.error) {
            detail.appendChild(el("div", "cb-lp-note error", `Could not read this run: ${st.error}`));
        } else if (!st.data.sources.length) {
            detail.appendChild(el("div", "cb-lp-note", "No prompts are recorded in this run (its images carry no prompt text)."));
        } else {
            renderSources();
            renderChecklist();
            renderNegative();
        }
        renderFooter();
    }

    function renderSources() {
        const box = el("div", "cb-lp-sources");
        box.setAttribute("data-cb-lp", "sources");
        st.data.sources.forEach((source, idx) => {
            const info = describeSource(source);
            const row = el("label", "cb-lp-source" + (idx === st.sourceIdx ? " active" : ""));
            row.setAttribute("data-kind", source.kind);
            const radio = el("input");
            radio.type = "radio";
            radio.name = "cb-lp-source";
            radio.checked = idx === st.sourceIdx;
            radio.onchange = () => { chooseSource(idx); renderDetail(); };
            row.appendChild(radio);
            row.appendChild(el("span", "cb-lp-source-title", info.title));
            const d = el("span", "cb-lp-source-detail", info.detail);
            d.title = info.detail;
            row.appendChild(d);
            box.appendChild(row);
        });
        detail.appendChild(box);
    }

    function renderChecklist() {
        const source = currentSource();
        const rows = source.prompts;
        const tools = el("div", "cb-lp-tools");
        const filter = el("input", "cb-lp-input");
        filter.type = "search";
        filter.placeholder = "Filter prompts…";
        filter.setAttribute("aria-label", "Filter prompts");
        filter.value = st.promptFilter;
        const count = el("span", "cb-lp-count");
        count.setAttribute("data-cb-lp", "selected-count");
        const list = el("div", "cb-lp-list");
        list.setAttribute("data-cb-lp", "prompts");

        const visibleIdx = () => rows.map((_, i) => i).filter(i => matchesFilter(rows[i].text, st.promptFilter));
        const updateCount = () => {
            count.textContent = `${st.selected.size.toLocaleString("en-US")} of ${rows.length.toLocaleString("en-US")} selected`;
            renderFooter();
        };
        const drawRows = () => {
            list.innerHTML = "";
            const idxs = visibleIdx();
            if (!idxs.length) { list.appendChild(el("div", "cb-lp-note", "No prompt matches the filter.")); return; }
            idxs.slice(0, MAX_VISIBLE_ROWS).forEach(i => {
                const p = rows[i];
                const row = el("label", "cb-lp-prompt" + (st.selected.has(i) ? " on" : ""));
                const box = el("input");
                box.type = "checkbox";
                box.checked = st.selected.has(i);
                box.onchange = () => {
                    if (box.checked) st.selected.add(i); else st.selected.delete(i);
                    row.classList.toggle("on", box.checked);
                    updateCount();
                };
                row.appendChild(box);
                const text = el("span", "cb-lp-prompt-text", p.text === "" ? "(empty prompt)" : p.text);
                text.title = p.text;
                row.appendChild(text);
                const badges = el("span", "cb-lp-badges");
                if (p.favorites > 0) {
                    const fav = el("span", "cb-lp-fav", `★ ${p.favorites}`);
                    fav.title = `${p.favorites} favorited image${p.favorites === 1 ? "" : "s"} used this prompt`;
                    badges.appendChild(fav);
                }
                if (p.images > 0) badges.appendChild(document.createTextNode(`${p.favorites > 0 ? " · " : ""}${p.images} img`));
                row.appendChild(badges);
                list.appendChild(row);
            });
            if (idxs.length > MAX_VISIBLE_ROWS) {
                list.appendChild(el("div", "cb-lp-note", `${(idxs.length - MAX_VISIBLE_ROWS).toLocaleString("en-US")} more prompts match but are not drawn. Narrow the filter to see them; All and None still reach them.`));
            }
            if (source.truncated && !st.promptFilter) {
                list.appendChild(el("div", "cb-lp-note", source.positive_groups
                    ? `Only the first ${rows.length.toLocaleString("en-US")} of ${formatPromptCount(source.total)} combinations are listed. Loading with everything selected keeps the whole group structure.`
                    : `Only the first ${rows.length.toLocaleString("en-US")} of ${formatPromptCount(source.total)} prompts are listed.`));
            }
        };
        filter.oninput = () => { st.promptFilter = filter.value; drawRows(); };

        const mini = (label, tip, fn) => {
            const b = el("button", "cb-lp-mini", label);
            b.type = "button";
            b.title = tip;
            b.onclick = () => { fn(visibleIdx()); drawRows(); updateCount(); };
            return b;
        };
        tools.appendChild(filter);
        tools.appendChild(mini("All", "Select every prompt (those matching the filter, when one is typed)", idxs => idxs.forEach(i => st.selected.add(i))));
        tools.appendChild(mini("None", "Clear the selection (of the prompts matching the filter, when one is typed)", idxs => idxs.forEach(i => st.selected.delete(i))));
        if (rows.some(p => p.favorites > 0)) {
            const favBtn = mini("★ Favorited", "Select only the prompts that produced at least one favorited image", idxs => {
                idxs.forEach(i => { if (rows[i].favorites > 0) st.selected.add(i); else st.selected.delete(i); });
            });
            favBtn.setAttribute("data-cb-lp", "favorited");
            tools.appendChild(favBtn);
        }
        tools.appendChild(count);
        detail.appendChild(tools);
        const finals = Number(source.final_prompts) || 0;
        if (finals > 0) {
            const hint = el("div", "cb-lp-hint", finals === rows.length
                ? "These are the final prompts the images were made with (no configured prompt on record), so LoRA trigger words added at the time are part of them."
                : `${finals.toLocaleString("en-US")} of these prompts are only known as the final text an image was made with, so LoRA trigger words added at the time are part of them.`);
            hint.setAttribute("data-cb-lp", "final-hint");
            detail.appendChild(hint);
        }
        detail.appendChild(list);
        drawRows();
        count.textContent = `${st.selected.size.toLocaleString("en-US")} of ${rows.length.toLocaleString("en-US")} selected`;
    }

    function renderNegative() {
        const source = currentSource();
        const negative = typeof source.negative === "string" ? source.negative : "";
        const box = el("div", "cb-lp-neg");
        if (!negative.trim()) {
            box.appendChild(el("div", null, "This prompt set has no negative prompt. Your current negative prompt is kept."));
            box.style.color = "#999";
            detail.appendChild(box);
            return;
        }
        const label = el("label");
        const check = el("input");
        check.type = "checkbox";
        check.checked = st.loadNegative;
        check.setAttribute("data-cb-lp", "negative");
        check.onchange = () => { st.loadNegative = check.checked; st.negativeTouched = true; renderFooter(); };
        negativeCheck = check;
        label.appendChild(check);
        label.appendChild(document.createTextNode("Also load the negative prompt"));
        if (source.negative_variants > 1) {
            label.appendChild(el("span", "cb-lp-count", `(the most used of ${source.negative_variants} on these images)`));
        }
        box.appendChild(label);
        const text = el("div", "cb-lp-neg-text", negative);
        text.title = negative;
        box.appendChild(text);
        detail.appendChild(box);
    }

    function renderFooter() {
        modeInputs.replace.checked = st.mode === "replace";
        modeInputs.add.checked = st.mode === "add";
        const result = outcome();
        summary.classList.remove("error");
        if (!result) { summary.textContent = ""; loadBtn.disabled = true; return; }
        if (result.error) {
            summary.textContent = result.error;
            summary.classList.add("error");
            loadBtn.disabled = true;
            return;
        }
        loadBtn.disabled = false;
        const n = (v) => `${formatPromptCount(v)} prompt${v === 1 ? "" : "s"}`;
        const current = Array.isArray(node.state.global_positive_groups) ? node.state.global_positive_groups : [];
        if (result.kept) {
            const dupes = st.selected.size - result.added;
            summary.textContent = `Adds ${n(result.added)} to your ${result.kept}` +
                (dupes > 0 ? ` (${dupes} already there)` : "") +
                (result.flattened ? ". Your current groups become one list." : ".");
        } else if (current.length && st.mode === "replace") {
            const had = countPromptCombinations(current);
            summary.textContent = `Replaces your ${n(had)} with ${n(result.count)}.`;
        } else {
            summary.textContent = `Loads ${n(result.count)}.`;
        }
    }

    loadBtn.onclick = () => {
        const source = currentSource();
        const result = outcome();
        if (!source || !result || result.error) return;
        node.state.global_positive_groups = result.groups;
        if (st.loadNegative && typeof source.negative === "string" && source.negative.trim()) {
            node.state.global_negative = source.negative;
        }
        ui.globalPromptsSectionCollapsed = false; // show what was loaded
        close();
        node.saveState();
        node.renderUI();
    };

    runFilter.oninput = () => { st.runFilter = runFilter.value; renderRuns(); };

    document.body.appendChild(overlay);
    renderRuns();
    renderDetail();
    runFilter.focus();

    fetchJson("/config_tester/list_sessions")
        .then(list => { st.sessions = Array.isArray(list) ? list.filter(s => s && s.name) : []; })
        .catch(e => { st.sessionsError = e.message || String(e); })
        .then(() => {
            if (!overlay.isConnected) return;
            renderRuns();
            // reopening the picker returns to the run used last time (several sets from one run, or a retry)
            const last = ui.loadPromptsLastRun;
            if (!st.session && last && st.sessions && st.sessions.some(s => s.name === last)) {
                selectRun(last).then(() => {
                    const active = runList.querySelector(".cb-lp-run.active");
                    if (active && active.scrollIntoView) active.scrollIntoView({ block: "nearest" });
                });
            }
        });

    return overlay;
}
