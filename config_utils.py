import json
import os
import re
import copy
import itertools
import folder_paths
import comfy.samplers

 

def expand_prompt_structure(item, limit=None):
    """Expand a (possibly nested) prompt structure into its final prompt strings.

    The rules of parse_prompt_input_nested: a non-list is one prompt, a flat list is OPTIONS, a list
    holding sub-lists is a SEQUENCE (Cartesian product of its parts, joined with ", ").
    `limit` returns only the first `limit` prompts without building the rest: the first N results of a
    product only ever use the first N entries of each part, so every part is cut to N as well.
    """
    # Base Case: string/primitive -> single option
    if not isinstance(item, list):
        return [str(item)]

    # Flat list of strings -> OPTIONS (OR logic)
    if not any(isinstance(sub, list) for sub in item):
        options = [str(x) for x in item]
        return options if limit is None else options[:limit]

    # List containing sub-lists -> SEQUENCE (AND logic, Cartesian product)
    # Each element is recursively resolved into its options, then we take the product
    normalized_groups = [expand_prompt_structure(sub, limit) for sub in item]
    combinations = itertools.product(*normalized_groups)
    if limit is not None:
        combinations = itertools.islice(combinations, limit)
    return [", ".join(combo) for combo in combinations]


def count_prompt_structure(item):
    """How many prompts expand_prompt_structure(item) returns, without expanding anything."""
    if not isinstance(item, list):
        return 1
    if not any(isinstance(sub, list) for sub in item):
        return len(item)
    total = 1
    for sub in item:
        total *= count_prompt_structure(sub)
    return total


def parse_prompt_input_nested(prompt_input: str):
    """
    Parse prompt input that supports plain text and arbitrarily deep nested arrays.
    Recursively creates Cartesian products from nested lists.

    Rules:
        - A plain string is a single prompt option
        - A flat list of strings ["a", "b"] = multiple OPTIONS (OR logic)
        - A list containing sub-lists = SEQUENCE (AND logic, Cartesian product)
        - Nesting can be arbitrarily deep

    Args:
        prompt_input: Plain text string OR JSON string containing prompts

    Returns:
        List of final prompt strings

    Examples:
        Plain text:     "my prompt"                                          -> ["my prompt"]
        Simple options: '["a", "b", "c"]'                                    -> ["a", "b", "c"]
        Cartesian:      '[["a", "b"], ["1", "2"]]'                           -> ["a, 1", "a, 2", "b, 1", "b, 2"]
        Recursive:      '["Photo of", ["a cat", "a dog"], ["in space", ["eating pizza", "sleeping"]]]'
                        -> ["Photo of, a cat, in space, eating pizza",
                            "Photo of, a cat, in space, sleeping",
                            "Photo of, a dog, in space, eating pizza",
                            "Photo of, a dog, in space, sleeping"]
    """

    # Handle None or empty string
    if not prompt_input or prompt_input.strip() == "":
        return [""]

    prompt_input = prompt_input.strip()

    # Try parsing as JSON
    try:
        parsed = json.loads(prompt_input)
    except (json.JSONDecodeError, ValueError):
        # Not valid JSON - treat as plain text
        if (prompt_input.startswith('"') and prompt_input.endswith('"')) or \
           (prompt_input.startswith("'") and prompt_input.endswith("'")):
            prompt_input = prompt_input[1:-1]
        return [prompt_input]

    # Handle empty parsed result
    if not parsed:
        return [""]

    # Start the recursion
    return expand_prompt_structure(parsed)


SESSION_PROMPTS_MAX = 5000  # prompts listed per source by the Builder's "Load prompts" picker
SESSION_PROMPTS_COUNT_CAP = 10 ** 15  # "total" of a source is capped here (still an exact JS number)


def _prompt_groups_from_positive(positive):
    """A config's `positive` (plain string, flat option list or nested structure) as Builder prompt groups.

    A string goes through the same reading the Generator gives it (parse_prompt_input_nested): text that is
    a JSON list is that structure, anything else is one prompt (quotes stripped, a JSON scalar as its str).
    Without this an API-submitted `"positive": "[\"a\", \"b\"]"` would load as ONE literal prompt while
    the run it came from made two.
    """
    if isinstance(positive, str):
        if not positive.strip():
            return []
        try:
            parsed = json.loads(positive.strip())
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, list):
            return _prompt_groups_from_positive(parsed)
        text = parse_prompt_input_nested(positive)[0]
        return [[text]] if text.strip() else []
    if isinstance(positive, list) and positive:
        if any(isinstance(part, list) for part in positive):
            return positive
        return [[str(part) for part in positive]]
    return []


def _negative_as_text(negative):
    """A config's `negative` as the Builder's negative text. A list of options becomes its JSON, which
    parse_prompt_input_nested expands again at run time."""
    if isinstance(negative, str):
        return negative
    if isinstance(negative, list) and negative:
        return json.dumps(negative, ensure_ascii=False)
    return ""


def _manifest_configs(meta):
    """The config list a run recorded in its manifest meta, or []. `configs_json` is a JSON string of
    either a list of configs or {"configs": [...]}."""
    raw = meta.get("configs_json")
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return []
    if isinstance(raw, dict):
        raw = raw.get("configs")
    return raw if isinstance(raw, list) else []


SESSION_PROMPTS_MAX_DEPTH = 900  # far past anything a run writes; below where recursion breaks


def _nesting_exceeds(value, limit=SESSION_PROMPTS_MAX_DEPTH):
    """True when lists/dicts nest deeper than limit. Iterative, so it answers the same on
    every platform: relying on RecursionError alone does not, because json's C encoder and
    the stack size differ between Windows and Linux builds."""
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, (list, tuple, dict)):
            if depth > limit:
                return True
            children = node.values() if isinstance(node, dict) else node
            stack.extend((child, depth + 1) for child in children)
    return False


def session_prompt_sources(manifest, max_prompts=SESSION_PROMPTS_MAX):
    """The prompt sets a previous run recorded, for the Builder's "Load prompts" picker.

    Takes a session manifest and returns {"item_count", "favorite_count", "sources": [...]}. A source is
        {"id", "kind", "positive_groups", "negative", "prompts": [{"text", "images", "favorites"}],
         "total", "truncated", ...}
    kind "global" / "custom": the prompt groups of the run's configs (meta.configs_json). One source per
        distinct (groups, negative) pair; "configs" lists the 1-based positions of the configs that used it.
    kind "node": the Generator node's own prompt inputs (meta.positive / meta.negative), offered only when
        a config relied on them (or no configs were recorded).
    kind "images": every distinct prompt found on the run's images, in generation order. Offered whenever
        the run has images, so runs without recorded configs (directory scans, old sessions) still load.
        It uses each image's configured prompt (config_positive) and falls back to the final prompt;
        "final_prompts" counts the listed prompts that only exist in that final form.
    "positive_groups" is the structure the Builder stores (state.global_positive_groups). "prompts" is its
    expansion, cut to max_prompts ("total" is the full count), each with the number of images and of
    favorited images that used that exact prompt. For kind "images" positive_groups is None: the listed
    prompts are the group, and sending the texts twice would double a payload that can reach megabytes.
    """
    if isinstance(manifest, list):  # very old manifests are a bare list of items
        manifest = {"items": manifest}
    if not isinstance(manifest, dict):
        manifest = {}
    meta = manifest.get("meta") if isinstance(manifest.get("meta"), dict) else {}
    items = manifest.get("items") if isinstance(manifest.get("items"), list) else []
    max_prompts = max(1, int(max_prompts))

    # prompt text -> [images, favorites, images that had the configured prompt on record]
    usage = {}      # manifests are newest first, so walk them backwards
    negatives = {}  # negative text -> images
    item_count = 0
    favorite_count = 0
    for item in reversed(items):
        if not isinstance(item, dict):
            continue
        item_count += 1
        favorited = bool(item.get("favorited"))
        favorite_count += favorited
        text = item.get("config_positive")  # the prompt as configured, before trigger words were added
        configured = isinstance(text, str) and bool(text.strip())
        if not configured:
            text = item.get("positive")
        if not isinstance(text, str) or not text.strip():
            continue
        stat = usage.setdefault(text, [0, 0, 0])
        stat[0] += 1
        stat[1] += favorited
        stat[2] += configured
        negative = item.get("config_negative")
        if not isinstance(negative, str):
            negative = item.get("negative")
        if isinstance(negative, str):
            negatives[negative] = negatives.get(negative, 0) + 1

    sources = []

    def add(kind, groups, negative, **extra):
        try:
            # capped: a product of thousands of groups is an int json cannot even print
            total = min(count_prompt_structure(groups), SESSION_PROMPTS_COUNT_CAP)
            texts = expand_prompt_structure(groups, max_prompts) if total > 0 else []
        except RecursionError:
            return  # nested hundreds of levels deep: not something a run produced, skip this set only
        if not texts:
            return
        prompts = []
        for text in texts:
            stat = usage.get(text) or (0, 0)
            prompts.append({"text": text, "images": stat[0], "favorites": stat[1]})
        source = {"id": f"{kind}-{len(sources) + 1}", "kind": kind, "positive_groups": groups,
                  "negative": negative, "prompts": prompts, "total": total, "truncated": total > len(prompts)}
        source.update(extra)
        sources.append(source)

    by_prompts = {}
    configs = _manifest_configs(meta)
    node_inputs_used = not any(isinstance(conf, dict) for conf in configs)
    for position, conf in enumerate(configs, 1):
        if not isinstance(conf, dict):
            continue
        if _nesting_exceeds(conf.get("positive")) or _nesting_exceeds(conf.get("negative")):
            continue  # nested absurdly deep: not something a run produced, skip this config only
        groups = _prompt_groups_from_positive(conf.get("positive"))
        if not groups:
            node_inputs_used = True  # this config ran on the Generator node's own prompt inputs
            continue
        kind = "global" if conf.get("_prompt_source") == "global" else "custom"
        try:
            negative = _negative_as_text(conf.get("negative"))
            key = json.dumps([kind, groups, negative], sort_keys=True, default=str)
        except RecursionError:
            continue  # nested hundreds of levels deep: not something a run produced, skip this config only
        entry = by_prompts.setdefault(key, {"kind": kind, "groups": groups, "negative": negative,
                                            "configs": [], "config_names": []})
        entry["configs"].append(position)
        name = conf.get("name")
        if isinstance(name, str) and name.strip():
            entry["config_names"].append(name.strip())
    for entry in sorted(by_prompts.values(), key=lambda e: e["kind"] != "global"):  # global prompts first
        add(entry["kind"], entry["groups"], entry["negative"],
            configs=entry["configs"], config_names=entry["config_names"])

    node_positive = meta.get("positive")
    if node_inputs_used and isinstance(node_positive, str) and node_positive.strip():
        add("node", _prompt_groups_from_positive(node_positive),
            meta.get("negative") if isinstance(meta.get("negative"), str) else "")

    if usage:
        texts = list(usage)[:max_prompts]
        sources.append({
            "id": f"images-{len(sources) + 1}", "kind": "images", "positive_groups": None,
            "negative": max(negatives, key=negatives.get) if negatives else "",  # the most used one
            "negative_variants": len(negatives),
            # listed prompts known only as the final text sent to the model (scans, old runs): LoRA trigger
            # words that were added at the time are part of them
            "final_prompts": sum(1 for t in texts if usage[t][2] == 0),
            "prompts": [{"text": t, "images": usage[t][0], "favorites": usage[t][1]} for t in texts],
            "total": len(usage), "truncated": len(usage) > len(texts),
        })

    return {"item_count": item_count, "favorite_count": favorite_count, "sources": sources}


SESSION_RENDER_SETUPS_MAX = 200  # setups listed by the Dashboard Upscale "HiRes model: From a previous run" picker


def _cast_number(value, kind):
    """float/int when the value parses (never for bool), else the value untouched."""
    if isinstance(value, bool) or value is None:
        return value
    try:
        return float(value) if kind is float else int(value)
    except (TypeError, ValueError, OverflowError):
        return value


def session_render_settings(manifest, max_setups=SESSION_RENDER_SETUPS_MAX):
    """The distinct render setups a previous run really used, for the Dashboard Upscale "HiRes model" picker.

    Takes a session manifest and returns {"item_count", "favorite_count", "setups": [...], "truncated", "total"}.
    Built from the ITEMS only; items that are not dicts, have no model, are `upscaled` or are `preview`
    are skipped. A setup is the group of images sharing (model, LoRA stack, VAE, sampler, scheduler, steps,
    cfg, clip_skip, model_type):
        {"id": "s1", "model", "model_type", "lora" ("None" or the expanded stack), "vae" ("Default" or a file),
         "sampler", "scheduler", "steps", "cfg", "clip_skip", "text_encoders", "clip_type",
         "images", "favorites", "example_file"}
    example_file is the `file` of the group's first favorited image, else of its first image, "first" meaning
    oldest (manifests are newest first). text_encoders / clip_type come from the group's first image. Sorted by
    favorites, then images (both descending), then first seen; cut to max_setups ("truncated", "total" = all).
    Never raises on garbage (bare-list manifests, non-dict meta, missing keys).
    """
    if isinstance(manifest, list):  # very old manifests are a bare list of items
        manifest = {"items": manifest}
    if not isinstance(manifest, dict):
        manifest = {}
    items = manifest.get("items") if isinstance(manifest.get("items"), list) else []
    try:
        max_setups = max(1, int(max_setups))
    except (TypeError, ValueError):
        max_setups = SESSION_RENDER_SETUPS_MAX

    item_count = 0
    favorite_count = 0
    groups = {}  # key -> setup (insertion order = first seen, oldest first)
    for item in reversed(items):  # manifests are newest first
        if not isinstance(item, dict):
            continue
        item_count += 1
        favorited = bool(item.get("favorited"))
        favorite_count += favorited
        if item.get("upscaled") or item.get("preview"):
            continue
        model = item.get("model")
        if not isinstance(model, str) or not model.strip():
            continue
        lora = item.get("lora_expanded") or item.get("lora") or "None"
        lora = lora if isinstance(lora, str) else str(lora)
        vae = item.get("vae") or "Default"
        steps = _cast_number(item.get("steps"), int)
        cfg = _cast_number(item.get("cfg"), float)
        clip_skip = _cast_number(item.get("clip_skip"), int)
        model_type = item.get("model_type") or "checkpoint"
        try:
            key = json.dumps([model, lora, vae, item.get("sampler"), item.get("scheduler"), steps, cfg, clip_skip,
                              model_type], default=str)
        except (TypeError, ValueError, RecursionError):
            continue
        setup = groups.get(key)
        if setup is None:
            encoders = item.get("text_encoders")
            setup = groups[key] = {
                "id": "", "model": model, "model_type": model_type, "lora": lora, "vae": vae,
                "sampler": item.get("sampler"), "scheduler": item.get("scheduler"),
                "steps": steps, "cfg": cfg, "clip_skip": clip_skip,
                "text_encoders": list(encoders) if isinstance(encoders, (list, tuple)) else [],
                "clip_type": item.get("clip_type") if isinstance(item.get("clip_type"), str) else "",
                "images": 0, "favorites": 0, "example_file": None, "_order": len(groups),
            }
        setup["images"] += 1
        setup["favorites"] += favorited
        file = item.get("file")
        if isinstance(file, str) and file:
            if setup["example_file"] is None:
                setup["example_file"] = file
            if favorited and not setup.get("_fav_example"):
                setup["example_file"] = file
                setup["_fav_example"] = True

    ordered = sorted(groups.values(), key=lambda s: (-s["favorites"], -s["images"], s["_order"]))
    total = len(ordered)
    setups = ordered[:max_setups]
    for number, setup in enumerate(setups, 1):
        setup["id"] = f"s{number}"
        setup.pop("_order", None)
        setup.pop("_fav_example", None)
    return {"item_count": item_count, "favorite_count": favorite_count, "setups": setups,
            "truncated": total > len(setups), "total": total}


def normalize_str(s):
    """Normalize string paths by replacing backslashes with forward slashes"""
    if isinstance(s, str):
        return s.replace("\\", "/").strip()
    return s


def parse_json_with_error(json_str, name):
    """Parse JSON string with helpful error messages"""
    try:
        return json.loads(json_str.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON Error in {name}: {e}")


def parse_float_input(input_str):
    """Parse float input that could be JSON array, comma-separated, or single value"""
    try:
        val = json.loads(input_str)
        if isinstance(val, list):
            return [float(x) for x in val]
        return [float(val)]
    except:
        try:
            if "," in input_str:
                return [float(x.strip()) for x in input_str.split(",")]
            return [float(input_str)]
        except:
            return [1.0]


def parse_string_input(input_str):
    """Parse string input that could be JSON array or single value"""
    try:
        val = json.loads(input_str.strip())
        if isinstance(val, list):
            return [str(x) for x in val]
        return [str(val)]
    except:
        return [input_str]


def get_files_from_folder(input_string, type_key):
    """
    Get files from a folder path, or return the input if it's a single file.
    
    Args:
        input_string: Path to file or folder (folder ends with /)
        type_key: Type of files to search for (e.g., "checkpoints", "loras")
        
    Returns:
        List of file paths
    """
    input_norm = input_string.replace("\\", "/")
    if ":" in input_norm:
        input_norm = input_norm.split(":")[0]
    if not input_norm.endswith("/"):
        return [input_string]
    
    target_folder = input_norm.rstrip("/")
    all_files = folder_paths.get_filename_list(type_key)
    found = []
    for f in all_files:
        f_norm = f.replace("\\", "/")
        if f_norm.startswith(target_folder + "/"):
            found.append(f)
    if not found:
        print(f"[GridTester] Warning: No files found in folder '{input_string}' for type '{type_key}'")
        return []
    return found


def parse_lora_definition(lora_string):
    """
    Parse LoRA definition string into list of (name, model_str, clip_str) tuples.
    
    Format: "lora1.safetensors:1.0:0.8 + lora2.safetensors:0.5:0.5"
    
    If no strength is specified, defaults to 1.0 for both model and CLIP.
    
    Args:
        lora_string: String defining LoRAs with optional strengths
        
    Returns:
        List of (name, model_strength, clip_strength) tuples
    """
    if lora_string == "None":
        return []
    definitions = []
    parts = lora_string.split(" + ")
    for part in parts:
        part = part.strip()
        if ":" in part:
            segments = part.split(":")
            name = segments[0].strip()
            m_str = float(segments[1]) if len(segments) > 1 else 1.0
            c_str = float(segments[2]) if len(segments) > 2 else m_str  # Default CLIP to same as model
            definitions.append((name, m_str, c_str))
        else:
            # No strength specified, default to 1.0 for both
            definitions.append((part, 1.0, 1.0))
    return definitions


def _expand_lora_weight_arrays(lora_string):
    """
    Expand LoRA weight arrays into individual LoRA strings.

    Supports array notation in strength values for grid searching:
    - "lora.safetensors:[0.5, 0.8]:1.0" -> ["lora.safetensors:0.5:1.0", "lora.safetensors:0.8:1.0"]
    - "lora.safetensors:1.0:[0.5, 0.8]" -> ["lora.safetensors:1.0:0.5", "lora.safetensors:1.0:0.8"]
    - "lora.safetensors:[0.5, 0.8]:[0.6, 1.0]" -> 4 combinations via Cartesian product
    - "lora1:[0.5, 0.8]:1.0 + lora2:1.0:1.0" -> expands lora1 weights, keeps lora2 fixed in each

    Args:
        lora_string: Single LoRA definition (may contain " + " for stacked LoRAs)

    Returns:
        List of expanded LoRA strings with concrete weight values
    """
    if lora_string == "None":
        return ["None"]

    # Split stacked LoRAs
    stack_parts = lora_string.split(" + ")

    # For each part, check if it has array weights
    parts_expansions = []
    has_arrays = False

    for part in stack_parts:
        part = part.strip()

        # Check for bracket notation in strength values
        # Match pattern: name:[array_or_value]:[array_or_value] or name:[array_or_value]
        bracket_match = re.search(r'\[[\d.,\s-]+\]', part)
        if not bracket_match:
            # No arrays in this part, keep as-is
            parts_expansions.append([part])
            continue

        has_arrays = True

        # Parse the part: split on ":" but respect brackets
        # Strategy: find the name (everything before first ":"), then parse strength fields
        segments = []
        current = ""
        depth = 0
        for ch in part:
            if ch == '[':
                depth += 1
                current += ch
            elif ch == ']':
                depth -= 1
                current += ch
            elif ch == ':' and depth == 0:
                segments.append(current)
                current = ""
            else:
                current += ch
        if current:
            segments.append(current)

        name = segments[0]

        # Parse each strength segment - could be "[0.5, 0.8]" or just "1.0"
        strength_lists = []
        for i in range(1, len(segments)):
            seg = segments[i].strip()
            if seg.startswith('[') and seg.endswith(']'):
                # Array notation - parse values
                inner = seg[1:-1]
                values = [v.strip() for v in inner.split(',') if v.strip()]
                strength_lists.append(values)
            else:
                strength_lists.append([seg])

        # Generate all combinations of strengths for this LoRA
        if strength_lists:
            combos = list(itertools.product(*strength_lists))
            expanded = [f"{name}:{':'.join(combo)}" for combo in combos]
            parts_expansions.append(expanded)
        else:
            parts_expansions.append([part])

    if not has_arrays:
        return [lora_string]

    # Cartesian product across stacked LoRAs
    result = []
    for combo in itertools.product(*parts_expansions):
        result.append(" + ".join(combo))

    if len(result) > 1:
        print(f"[GridTester] 🎛️ LoRA weight arrays expanded to {len(result)} combinations")

    return result


def expand_lora_stack(lora_input):
    """
    Expand LoRA stacks with folder support and weight array expansion.

    Handles formats like:
    - "lora.safetensors"
    - "lora.safetensors:0.8:0.6"
    - "lora.safetensors:[0.5, 0.8]:1.0" (weight array - grid searches strengths)
    - "lora1:0.8:0.6 + lora2:1.0:1.0"
    - "folder/ + lora.safetensors" (expands each LoRA individually)
    - "folder/* + lora.safetensors" (stacks ALL LoRAs in folder together)
    - "folder/:0.8:0.6 + lora.safetensors"
    - "folder/*:0.8:0.6" (stacks ALL LoRAs with same strength)

    Args:
        lora_input: LoRA specification string or list

    Returns:
        List of expanded LoRA stack strings
    """
    def to_list(x):
        return x if isinstance(x, list) else [x]

    raw_loras = to_list(lora_input)
    expanded_loras = []

    for l in raw_loras:
        if l == "None":
            expanded_loras.append("None")
            continue

        stack_parts = l.split(" + ")
        expanded_parts = []

        for part in stack_parts:
            if ":" in part:
                p_split = part.split(":", 1)
                base_path = p_split[0].strip()
                args = ":" + p_split[1].strip()
            else:
                base_path = part.strip()
                args = ""

            norm_path = base_path.replace("\\", "/")

            # Check for folder/* syntax (stack all together)
            if norm_path.endswith("/*") or (norm_path.endswith("*") and "/" in norm_path):
                # Remove the /* or * suffix
                folder_path = norm_path.rstrip("/*").rstrip("*").rstrip("/")
                found_files = get_files_from_folder(folder_path + "/", "loras")

                if found_files:
                    # Stack ALL files together as a single entry (not separate combinations)
                    stacked = " + ".join([f"{f}{args}" for f in found_files])
                    expanded_parts.append([stacked])
                    print(f"[GridTester] 📚 Folder/* syntax: Stacking {len(found_files)} LoRAs from '{folder_path}' together")
                else:
                    print(f"[GridTester] ⚠️ No LoRAs found in folder: {folder_path}")
                    expanded_parts.append([])

            # Check for regular folder/ syntax (expand individually)
            elif norm_path.endswith("/"):
                found_files = get_files_from_folder(base_path, "loras")
                expanded_parts.append([f"{f}{args}" for f in found_files])
            else:
                expanded_parts.append([part])

        # Skip if any part expanded to empty
        if not all(expanded_parts):
            continue

        for combo in itertools.product(*expanded_parts):
            joined = " + ".join(combo)
            # Now expand any weight arrays in the joined result
            weight_expanded = _expand_lora_weight_arrays(joined)
            expanded_loras.extend(weight_expanded)

    return expanded_loras


def _normalize_ltx_audio_mode(entry):
    """Convert audio_mode='both' to ['on', 'off'] for cartesian expansion."""
    if entry.get("audio_mode") == "both":
        e = dict(entry)
        e["audio_mode"] = ["on", "off"]
        return e
    return entry


def _expand_ltx_entry(entry):
    """Expand a single ltx_video entry into a list of fully-resolved LTX configs.

    Each LTX field that is a list (except clip_models which has special semantics)
    contributes a Cartesian axis. Returns a list of dicts ready for the orchestrator.
    """
    e = _normalize_ltx_audio_mode(entry)

    def to_list(x):
        return x if isinstance(x, list) else [x]

    # clip_models special case:
    # - [str, str] (2 strings) -> single value (a CLIP pair)
    # - [[str, str], [str, str], ...] -> sweep
    raw_clip = e.get("clip_models", ["", ""])
    if isinstance(raw_clip, list) and len(raw_clip) == 2 and all(isinstance(c, str) for c in raw_clip):
        clip_options = [raw_clip]
    elif isinstance(raw_clip, list) and all(isinstance(c, list) for c in raw_clip):
        clip_options = raw_clip
    else:
        clip_options = [raw_clip]

    # input_image: special-case folder expansion before to_list
    raw_input_image = e.get("input_image")
    if isinstance(raw_input_image, str) and raw_input_image and (raw_input_image.endswith("/") or raw_input_image.endswith("\\")):
        folder_path = raw_input_image.rstrip("/\\")
        if os.path.isdir(folder_path):
            exts = (".png", ".jpg", ".jpeg", ".webp")
            input_image_axis = sorted(
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(exts)
            )
            if not input_image_axis:
                input_image_axis = [None]  # empty folder → text-to-video
        else:
            # Folder doesn't exist on disk — leave as-is, preflight will surface the error
            input_image_axis = [raw_input_image]
    else:
        input_image_axis = to_list(raw_input_image) if raw_input_image is not None else [None]

    # positive / negative: run through parse_prompt_input_nested so that nested
    # array syntax from the Config Builder's Cartesian prompt builder is expanded
    # correctly. Mirrors the same logic used in expand_configs() for the image path.
    # A plain string passes through unchanged; [["p1", "p2"]] (Config Builder output)
    # is treated as a flat list of 2 option strings -> 2 separate video runs.
    def _expand_prompt_field(raw):
        if isinstance(raw, (list, tuple)):
            result = parse_prompt_input_nested(json.dumps(list(raw)))
        elif isinstance(raw, str) and raw.strip():
            result = parse_prompt_input_nested(raw)
        else:
            result = [""]
        return [str(p) for p in result]

    # All other fields: simple to_list
    field_axes = {
        "model": to_list(e.get("model", "")),
        "clip_models": clip_options,
        "vae_video": to_list(e.get("vae_video", "")),
        "vae_audio": to_list(e.get("vae_audio", "")),
        "latent_upscaler": to_list(e.get("latent_upscaler", "")),
        "duration_seconds": to_list(e.get("duration_seconds", 5)),
        "frame_rate": to_list(e.get("frame_rate", 25)),
        "sampler_stage1": to_list(e.get("sampler_stage1", "euler_ancestral_cfg_pp")),
        "sampler_stage2": to_list(e.get("sampler_stage2", "euler_cfg_pp")),
        "sigmas_stage1": to_list(e.get("sigmas_stage1", "")),
        "sigmas_stage2": to_list(e.get("sigmas_stage2", "")),
        "cfg": to_list(e.get("cfg", 1.0)),
        "seed": to_list(e.get("seed", 0)),
        "input_image": input_image_axis,
        "image_strength_stage1": to_list(e.get("image_strength_stage1", 0.8)),
        "image_strength_stage2": to_list(e.get("image_strength_stage2", 1.0)),
        "img_compression": to_list(e.get("img_compression", 18)),
        "audio_mode": to_list(e.get("audio_mode", "on")),
        "lora": to_list(e.get("lora", "None")),
        "positive": _expand_prompt_field(e.get("positive", "")),
        "negative": _expand_prompt_field(e.get("negative", "")),
        "width": to_list(e.get("width", 446)),
        "height": to_list(e.get("height", 576)),
    }

    keys = list(field_axes.keys())
    values = [field_axes[k] for k in keys]

    expanded = []
    for combo in itertools.product(*values):
        cfg = dict(zip(keys, combo))
        cfg["model_type"] = "ltx_video"
        expanded.append(cfg)
    return expanded


_EXTRA_SEEDS_SALT = "uscg-extra-seeds-v1"


def derive_extra_seeds(base_seed, count):
    """Deterministic extra seeds for "Additional Random Seeds".

    The same (base_seed, count prefix) always yields the same seeds, so a
    re-run or an interrupted run resumed later (skip matching is by seed)
    renders the same images; a different base seed yields different extras.
    """
    import random
    try:
        count = int(count)
    except (TypeError, ValueError):
        return []
    if count <= 0:
        return []
    rng = random.Random(f"{_EXTRA_SEEDS_SALT}:{base_seed}")
    return [rng.randint(0, 2**32 - 1) for _ in range(count)]


def expand_configs(raw_configs, pos_prompts, neg_prompts, denoise_values, seed, extra_seeds, ckpt_name=None):
    """
    Expand raw config entries into full configuration combinations.

    Supports per-config prompts: if a config entry has "positive" and/or "negative" keys,
    those override the external pos_prompts/neg_prompts for that entry. This allows each
    config to define its own nested array prompts for Cartesian product expansion.

    Args:
        raw_configs: List of config dictionaries with potentially wildcarded values
        pos_prompts: List of positive prompts (fallback when config doesn't define prompts)
        neg_prompts: List of negative prompts (fallback when config doesn't define prompts)
        denoise_values: List of denoise values
        seed: Base seed value
        extra_seeds: List of additional random seeds
        ckpt_name: Checkpoint name from node input (used as default when model is "Default")

    Returns:
        List of fully expanded config dictionaries
    """
    ALL_SCHEDULERS = comfy.samplers.KSampler.SCHEDULERS
    ALL_SAMPLERS = comfy.samplers.KSampler.SAMPLERS
    expanded = []

    # Default prompt pairing strategy (used when config doesn't define its own prompts)
    if len(pos_prompts) > 1 and len(neg_prompts) > 1 and len(pos_prompts) == len(neg_prompts):
        print("[GridTester] Detected matching prompt lists. Using 1-to-1 Pairing.")
        default_prompt_pairs = list(zip(pos_prompts, neg_prompts))
    else:
        default_prompt_pairs = list(itertools.product(pos_prompts, neg_prompts))

    def to_list(x):
        return x if isinstance(x, list) else [x]

    for entry in raw_configs:
        # Branch early for workflow sweeps: the entry carries an API-format workflow + bindings
        if entry.get("model_type") == "workflow":
            try:
                from .workflow_sweep import expand_workflow_entry
            except ImportError:
                from workflow_sweep import expand_workflow_entry
            expanded.extend(expand_workflow_entry(entry, extra_seeds, pos_prompts, neg_prompts))
            continue

        # Branch early for LTX video — different field shape, separate cartesian
        if entry.get("model_type") == "ltx_video":
            expanded.extend(_expand_ltx_entry(entry))
            continue

        # ==== PER-CONFIG PROMPT HANDLING ====
        # If this config defines its own prompts, parse them and use instead of defaults
        if "positive" in entry or "negative" in entry:
            raw_positive = entry.get("positive", "")
            raw_negative = entry.get("negative", "")

            # Handle both string and already-parsed list/nested-list formats
            if isinstance(raw_positive, (list, tuple)):
                # Already a list/nested structure - pass as JSON string for parse_prompt_input_nested
                config_pos = parse_prompt_input_nested(json.dumps(raw_positive))
            elif isinstance(raw_positive, str) and raw_positive.strip():
                config_pos = parse_prompt_input_nested(raw_positive)
            else:
                config_pos = pos_prompts  # Fallback to external

            if isinstance(raw_negative, (list, tuple)):
                config_neg = parse_prompt_input_nested(json.dumps(raw_negative))
            elif isinstance(raw_negative, str) and raw_negative.strip():
                config_neg = parse_prompt_input_nested(raw_negative)
            else:
                config_neg = neg_prompts  # Fallback to external

            # Build prompt pairs for this config entry
            if len(config_pos) > 1 and len(config_neg) > 1 and len(config_pos) == len(config_neg):
                entry_prompt_pairs = list(zip(config_pos, config_neg))
            else:
                entry_prompt_pairs = list(itertools.product(config_pos, config_neg))

            if entry_prompt_pairs:
                print(f"[GridTester] Config defines {len(entry_prompt_pairs)} prompt combinations (overriding node inputs)")
        else:
            entry_prompt_pairs = default_prompt_pairs

        # Expand wildcards
        samplers = ALL_SAMPLERS if entry.get("sampler") == "*" else to_list(entry.get("sampler", "euler"))
        schedulers = ALL_SCHEDULERS if entry.get("scheduler") == "*" else to_list(entry.get("scheduler", "normal"))
        steps_l = to_list(entry.get("steps", 20))
        cfgs = to_list(entry.get("cfg", 7.0))
        clip_skips = to_list(entry.get("clip_skip", 0))

        # Extract model type and related fields for non-checkpoint models
        model_type = entry.get("model_type", "checkpoint")
        clip_type_str = entry.get("clip_type", "stable_diffusion")
        text_encoders = entry.get("text_encoders", [])
        gguf_options = entry.get("gguf_options", {})

        # Expand model folders (using correct folder type based on model_type)
        raw_models = to_list(entry.get("model", "Default"))
        expanded_models = []
        if model_type == "gguf":
            model_folder = "unet_gguf"
        elif model_type == "diffusion_model":
            model_folder = "diffusion_models"
        else:
            model_folder = "checkpoints"

        for m in raw_models:
            if m == "Default":
                # Use the checkpoint name from node input instead of "Default"
                if ckpt_name:
                    expanded_models.append(ckpt_name)
                else:
                    expanded_models.append("Default")
            else:
                expanded_models.extend(get_files_from_folder(m, model_folder))

        # Expand VAE list
        raw_vaes = to_list(entry.get("vae", "Default"))

        # Expand LoRA stacks (strengths are now in the lora string itself)
        expanded_loras = expand_lora_stack(entry.get("lora", "None"))

        # Get LoRA trigger word omissions (if specified)
        lora_omit_triggers = entry.get("lora_omit_triggers", [])
        if not isinstance(lora_omit_triggers, list):
            lora_omit_triggers = [lora_omit_triggers]

        # Get LoRA trigger word append settings (if specified)
        lora_triggerwords_append_settings = entry.get("lora_triggerwords_append_settings", {})
        if not isinstance(lora_triggerwords_append_settings, dict):
            lora_triggerwords_append_settings = {}

        # Get model-specific prompt prefix/suffix (quality tags for specific model families)
        model_prompt_prefix = entry.get("model_prompt_prefix", "")
        model_prompt_suffix = entry.get("model_prompt_suffix", "")
        if not isinstance(model_prompt_prefix, str):
            model_prompt_prefix = str(model_prompt_prefix)
        if not isinstance(model_prompt_suffix, str):
            model_prompt_suffix = str(model_prompt_suffix)

        # Get attention mode(s) for testing different attention implementations
        # Valid: "default", "xformers", "pytorch", "flash", "sage", "sage3", "sub_quad", "split", "*"
        VALID_ATTENTION_MODES = ["default", "xformers", "pytorch", "flash", "sage", "sage3", "sub_quad", "split"]
        raw_attention = to_list(entry.get("attention_mode", "default"))
        if raw_attention == ["*"]:
            attention_modes = VALID_ATTENTION_MODES
        else:
            attention_modes = [a for a in raw_attention if a in VALID_ATTENTION_MODES] or ["default"]

        # Per-config resolutions (override sampler's resolutions_json when present)
        raw_resolutions = entry.get("resolutions", None)
        if raw_resolutions and isinstance(raw_resolutions, list) and len(raw_resolutions) > 0:
            config_resolutions = [tuple(r) for r in raw_resolutions]  # [(w, h), ...]
        else:
            config_resolutions = [None]  # Single None = no override, use global resolutions

        # Extra Model & Sampling Options
        # Model sampling override: can be "none" or a specific type
        raw_model_sampling = entry.get("model_sampling_override", "none")
        if isinstance(raw_model_sampling, list):
            model_sampling_overrides = raw_model_sampling
        else:
            model_sampling_overrides = [raw_model_sampling]

        # Model sampling shift values (comma-separated string -> list of floats)
        raw_shift = entry.get("model_sampling_shift", "1.73")
        model_sampling_shifts = [float(s.strip()) for s in str(raw_shift).split(",") if s.strip()]
        if not model_sampling_shifts:
            model_sampling_shifts = [1.73]

        # Flux-specific shift values
        raw_flux_max = entry.get("model_sampling_flux_max_shift", "1.15")
        flux_max_shifts = [float(s.strip()) for s in str(raw_flux_max).split(",") if s.strip()]
        if not flux_max_shifts:
            flux_max_shifts = [1.15]

        raw_flux_base = entry.get("model_sampling_flux_base_shift", "0.5")
        flux_base_shifts = [float(s.strip()) for s in str(raw_flux_base).split(",") if s.strip()]
        if not flux_base_shifts:
            flux_base_shifts = [0.5]

        # Advanced sampling pipeline
        use_advanced = entry.get("use_advanced_sampling", False)
        if use_advanced:
            advanced_sampling_values = [True, False]  # Grid: test with and without
        else:
            advanced_sampling_values = [False]

        raw_guider = entry.get("advanced_guider", "cfg_guider")
        advanced_guiders = to_list(raw_guider) if use_advanced else ["cfg_guider"]

        raw_scheduler_adv = entry.get("advanced_scheduler", "basic")
        advanced_schedulers = to_list(raw_scheduler_adv) if use_advanced else ["basic"]

        # Flux guidance
        use_flux_guid = entry.get("use_flux_guidance", False)
        if use_flux_guid:
            raw_guid_val = entry.get("flux_guidance_value", "3.5")
            flux_guidance_values = [float(v.strip()) for v in str(raw_guid_val).split(",") if v.strip()]
            if not flux_guidance_values:
                flux_guidance_values = [3.5]
        else:
            flux_guidance_values = [0.0]  # 0.0 = disabled sentinel

        # Build all combinations
        base_combos = []
        for combo in itertools.product(samplers, schedulers, steps_l, cfgs, clip_skips, expanded_loras,
                                      denoise_values, entry_prompt_pairs, expanded_models, raw_vaes,
                                      attention_modes, model_sampling_overrides, model_sampling_shifts,
                                      flux_max_shifts, flux_base_shifts,
                                      advanced_sampling_values, advanced_guiders, advanced_schedulers,
                                      flux_guidance_values, config_resolutions):
            # Skip redundant model sampling parameter combinations
            override = combo[11]
            if override == "none":
                # Skip all but first shift values when override is disabled
                if combo[12] != model_sampling_shifts[0] or combo[13] != flux_max_shifts[0] or combo[14] != flux_base_shifts[0]:
                    continue
            elif override == "flux":
                # Skip non-flux shift values
                if combo[12] != model_sampling_shifts[0]:
                    continue
            else:  # aura_flow or sd3
                # Skip flux shift values
                if combo[13] != flux_max_shifts[0] or combo[14] != flux_base_shifts[0]:
                    continue

            # Skip advanced sampling sub-options when advanced sampling is off
            if not combo[15]:  # use_advanced_sampling == False
                if combo[16] != advanced_guiders[0] or combo[17] != advanced_schedulers[0]:
                    continue

            base_combos.append({
                "sampler": combo[0],
                "scheduler": combo[1],
                "steps": combo[2],
                "cfg": combo[3],
                "clip_skip": combo[4],
                "lora": combo[5],
                "denoise": combo[6],
                "positive": combo[7][0],
                "negative": combo[7][1],
                "model": combo[8],
                "vae": combo[9],
                "attention_mode": combo[10],
                "model_sampling_override": combo[11],
                "model_sampling_shift": combo[12],
                "model_sampling_flux_max_shift": combo[13],
                "model_sampling_flux_base_shift": combo[14],
                "use_advanced_sampling": combo[15],
                "advanced_guider": combo[16],
                "advanced_scheduler": combo[17],
                "flux_guidance_value": combo[18],
                "use_deep_shrink": entry.get("use_deep_shrink", False),
                "deep_shrink_block_number": entry.get("deep_shrink_block_number", 3),
                "deep_shrink_downscale_factor": entry.get("deep_shrink_downscale_factor", 2.0),
                "deep_shrink_start_percent": entry.get("deep_shrink_start_percent", 0.0),
                "deep_shrink_end_percent": entry.get("deep_shrink_end_percent", 0.35),
                "deep_shrink_downscale_after_skip": entry.get("deep_shrink_downscale_after_skip", True),
                "deep_shrink_downscale_method": entry.get("deep_shrink_downscale_method", "bicubic"),
                "deep_shrink_upscale_method": entry.get("deep_shrink_upscale_method", "bicubic"),
                # Skip Layer Guidance (SkipLayerGuidanceDiTSimple) — on/off per entry, like Deep Shrink
                "use_slg": bool(entry.get("use_slg", False)),
                "slg_double_layers": str(entry.get("slg_double_layers", "") or ""),
                "slg_single_layers": str(entry.get("slg_single_layers", "22") or ""),
                "slg_start_percent": float(entry.get("slg_start_percent", 0.0)),
                "slg_end_percent": float(entry.get("slg_end_percent", 0.5)),
                "resolution": combo[19],  # (w, h) tuple or None
                # Per-entry seed override (Revise modal sets this explicitly).
                # Builder UI does NOT emit entry["seed"] — it uses the node-level
                # seed widget instead — so this fall-through is safe for that flow.
                "seed": int(entry["seed"]) if entry.get("seed") not in (None, "") else seed,
                "seed_behavior": entry.get("seed_behavior", "fixed"),
                "full_run_seed_behavior": entry.get("full_run_seed_behavior", "fixed"),
                "model_type": model_type,
                "clip_type": clip_type_str,
                "text_encoders": list(text_encoders),
                "gguf_options": dict(gguf_options) if gguf_options else {},
                "lora_omit_triggers": list(lora_omit_triggers),
                "lora_triggerwords_append_settings": dict(lora_triggerwords_append_settings),
                "model_prompt_prefix": model_prompt_prefix.strip(),
                "model_prompt_suffix": model_prompt_suffix.strip()
            })

        # Apply full_run_seed override (per-config seed that overrides node seed)
        full_run_seed = entry.get("full_run_seed", 0)
        if full_run_seed and int(full_run_seed) > 0:
            for c in base_combos:
                c["seed"] = int(full_run_seed)

        # Apply base seed and extra seeds
        for c in base_combos:
            expanded.append(c)
            for extra_seed in extra_seeds:
                new_c = copy.deepcopy(c)
                new_c["seed"] = extra_seed
                expanded.append(new_c)

    return expanded


def prepare_input_jobs(optional_latent, resolutions, downscale_ratio=8):
    """
    Prepare input jobs from either optional latent or resolution list.

    For a latent input, width/height are a placeholder (cells x downscale_ratio) until the
    model is known; "latent_cells" carries (cells_w, cells_h) and the orchestrator resolves
    the real pixel size per job with latent_job_pixel_size() once that job's model is loaded.
    
    Args:
        optional_latent: Optional latent tensor input
        resolutions: List of [width, height] pairs
        downscale_ratio: placeholder pixels per latent cell (default 8)
        
    Returns:
        List of job dictionaries with label, width, height, latent, batch_idx
    """
    input_jobs = []
    
    if optional_latent is not None:
        batch_count = optional_latent["samples"].shape[0]
        for i in range(batch_count):
            single_sample = optional_latent["samples"][i].unsqueeze(0)
            cells_w, cells_h = int(single_sample.shape[3]), int(single_sample.shape[2])
            input_jobs.append({
                "label": f"Input {i+1}",
                "width": cells_w * downscale_ratio,
                "height": cells_h * downscale_ratio,
                "latent_cells": (cells_w, cells_h),
                "latent": {"samples": single_sample},
                "batch_idx": i
            })
    else:
        for res in resolutions:
            input_jobs.append({
                "label": f"{res[0]}x{res[1]}",
                "width": res[0],
                "height": res[1],
                "latent": None,
                "batch_idx": 0
            })
    
    return input_jobs


def latent_job_pixel_size(job, downscale_ratio):
    """(w, h) in pixels of an input job. Latent-input jobs: cells x the model's latent ratio (8 SD/SDXL/Flux.1, 16 Flux.2/MOSS/Krea 2); resolution jobs: unchanged."""
    cells = job.get("latent_cells") if isinstance(job, dict) else None
    if not cells:
        return job["width"], job["height"]
    r = int(downscale_ratio) if downscale_ratio else 8
    return int(cells[0]) * r, int(cells[1]) * r


def sanitize_session_name(session_name):
    """Sanitize session name to be filesystem-safe"""
    session_name = re.sub(r'[^\w\-]', '', session_name)
    if not session_name:
        session_name = "default_session"
    return session_name

# ==============================================================================
# Job plan, job ordering, config fingerprints and preview-pass helpers.
# All pure Python (no torch) so they can be unit-tested without ComfyUI.
# ==============================================================================

import hashlib

JOB_ORDERS = ("as_written", "minimize_reloads")


def run_meta_extras(session_settings, has_optional_inputs):
    """Manifest-meta keys that let the Dashboard re-queue this session headless (POST /config_tester/run).
    meta.configs_json only holds the configs list (sampler_node strips _session_settings)."""
    ss = session_settings if isinstance(session_settings, dict) else {}
    return {"session_settings": json.loads(json.dumps(ss, default=str)),
            "has_optional_inputs": bool(has_optional_inputs)}


def job_order_note(before, after):
    """None when minimize_reloads changed the switch counts, else a note saying it changed nothing."""
    if before != after:
        return None
    return ("minimize_reloads changed nothing: this grid is already grouped by model (it only helps when LoRA "
            "folders or random LoRA picks expand into different stacks, or a batched latent makes each model "
            "run once per latent)")


def build_job_plan(expanded, input_jobs):
    """Flatten the nested ``for job in input_jobs: for conf in expanded`` loop.

    Returns entries in exactly the order the nested loop visits them:
    ``{"conf", "conf_idx", "job_idx", "job", "w", "h", "batch_idx"}``.
    A config with its own ``resolution`` appears only once (at job_idx 0), takes
    w/h from that resolution and uses batch_idx 0. w/h/batch_idx are set fresh for
    every entry, so a per-config resolution can never leak into later configs.
    ``len(plan)`` equals ``configs_with_res + configs_without_res * len(input_jobs)``.
    """
    plan = []
    for job_idx, job in enumerate(input_jobs):
        for conf_idx, conf in enumerate(expanded):
            w, h = job["width"], job["height"]
            batch_idx = job["batch_idx"]
            if conf.get("resolution") is not None:
                if job_idx > 0:
                    continue
                w, h = conf["resolution"]
                batch_idx = 0
            plan.append({
                "conf": conf, "conf_idx": conf_idx, "job_idx": job_idx,
                "job": job, "w": w, "h": h, "batch_idx": batch_idx,
            })
    return plan


def _norm_vae_value(v):
    if not v or str(v) in ("None", "none"):
        return "Default"
    return v


def _plan_hashable(v):
    if isinstance(v, (list, tuple)):
        return tuple(_plan_hashable(x) for x in v)
    return v


def order_job_plan(plan, mode, model_key_fn):
    """Order a flat job plan.

    ``as_written`` returns the plan unchanged. ``minimize_reloads`` does a stable
    sort on (model, lora, vae, resolution, prompt) where every rank is the
    FIRST-APPEARANCE index of the value in the as-written plan, so groups keep
    their written relative order (nothing is sorted alphabetically).
    """
    if mode != "minimize_reloads" or len(plan) < 2:
        return plan

    def _rank_table(values):
        table = {}
        for v in values:
            if v not in table:
                table[v] = len(table)
        return table

    def _fields(pj):
        c = pj["conf"]
        return (
            _plan_hashable(model_key_fn(c)),
            c.get("lora_expanded", c.get("lora", "None")),
            _norm_vae_value(c.get("vae", "Default")),
            (pj["w"], pj["h"], pj["batch_idx"]),
            (c.get("positive", ""), c.get("negative", "")),
        )

    fields = [_fields(pj) for pj in plan]
    tables = [_rank_table(f[i] for f in fields) for i in range(5)]
    keys = [tuple(tables[i][f[i]] for i in range(5)) for f in fields]
    order = sorted(range(len(plan)), key=lambda i: keys[i])  # stable
    return [plan[i] for i in order]


def count_switches(plan, model_key_fn):
    """Count reload-relevant transitions along a plan (the first job counts as a load).

    model_loads: changes of model key; lora_switches: changes of (model key, LoRA
    stack); vae_switches: changes of (model key, VAE); res_changes: changes of
    (w, h) between consecutive jobs (the first job does not count).
    """
    out = {"model_loads": 0, "lora_switches": 0, "vae_switches": 0, "res_changes": 0}
    prev = None
    for pj in plan:
        c = pj["conf"]
        mk = _plan_hashable(model_key_fn(c))
        lora = c.get("lora_expanded", c.get("lora", "None"))
        vae = _norm_vae_value(c.get("vae", "Default"))
        res = (pj["w"], pj["h"])
        if prev is None:
            out["model_loads"] += 1
            out["lora_switches"] += 1
            out["vae_switches"] += 1
        else:
            if mk != prev[0]:
                out["model_loads"] += 1
            if (mk, lora) != (prev[0], prev[1]):
                out["lora_switches"] += 1
            if (mk, vae) != (prev[0], prev[2]):
                out["vae_switches"] += 1
            if res != prev[3]:
                out["res_changes"] += 1
        prev = (mk, lora, vae, res)
    return out


FP_VERSION = "fp1"
_FP_EXTRA_FIELDS = (
    "model_sampling_override", "model_sampling_shift", "model_sampling_flux_max_shift",
    "model_sampling_flux_base_shift", "use_advanced_sampling", "advanced_guider", "advanced_scheduler",
    "flux_guidance_value", "use_deep_shrink", "deep_shrink_block_number", "deep_shrink_downscale_factor",
    "deep_shrink_start_percent", "deep_shrink_end_percent", "deep_shrink_downscale_after_skip",
    "deep_shrink_downscale_method", "deep_shrink_upscale_method", "use_slg", "slg_double_layers",
    "slg_single_layers", "slg_start_percent", "slg_end_percent",
)


def _fp_round(x):
    try:
        return round(float(x), 4)
    except (TypeError, ValueError):
        return x


def config_fingerprint(conf, width, height, seed=None, upscale_pipeline=None):
    """Stable identity of one grid cell (a config at a FULL resolution and seed).

    Works on a conf or on a manifest item (items are conf copies plus extra keys).
    Steps, preview_*/full_* keys and bookkeeping fields are excluded on purpose, so a
    preview (fewer steps) and its full render share one fingerprint.
    """
    lora = conf.get("lora_expanded") or conf.get("lora") or "None"
    pos = conf.get("config_positive")
    if pos is None:
        pos = conf.get("positive", "")
    neg = conf.get("config_negative")
    if neg is None:
        neg = conf.get("negative", "")
    s = seed if seed is not None else conf.get("seed", 0)
    try:
        s = int(s)
    except (TypeError, ValueError):
        pass
    try:
        clip_skip = int(conf.get("clip_skip", 0) or 0)
    except (TypeError, ValueError):
        clip_skip = 0
    payload = {
        "model": conf.get("model"),
        "model_type": conf.get("model_type", "checkpoint"),
        "lora": lora,
        "vae": _norm_vae_value(conf.get("vae", "Default")),
        "text_encoders": list(conf.get("text_encoders", []) or []),
        "clip_type": conf.get("clip_type", "stable_diffusion"),
        "clip_skip": clip_skip,
        "attention_mode": conf.get("attention_mode", "default"),
        "sampler": conf.get("sampler"),
        "scheduler": conf.get("scheduler"),
        "cfg": _fp_round(conf.get("cfg")),
        "denoise": _fp_round(conf.get("denoise")),
        "seed": s,
        "positive": str(pos).strip(),
        "negative": str(neg).strip(),
        "width": int(width),
        "height": int(height),
        "upscale_pipeline": upscale_pipeline or "",
    }
    for k in _FP_EXTRA_FIELDS:
        if k in conf:
            v = conf[k]
            payload[k] = _fp_round(v) if isinstance(v, float) else v
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{FP_VERSION}:" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def item_fingerprint(item):
    """Fingerprint of a manifest item: stored ``config_fp`` or computed (legacy items)."""
    fp = item.get("config_fp")
    if fp:
        return fp
    w = item.get("full_width", item.get("width"))
    h = item.get("full_height", item.get("height"))
    probe = item
    if "full_cfg" in item:
        probe = dict(item)
        probe["cfg"] = item["full_cfg"]
    try:
        return config_fingerprint(probe, w, h, item.get("seed"))
    except (TypeError, ValueError):
        return None


def preview_dims(width, height, scale, ratio):
    """Snap a scaled preview resolution to the model's latent ratio (never below one cell)."""
    try:
        ratio = int(ratio)
    except (TypeError, ValueError):
        ratio = 8
    if ratio <= 0:
        ratio = 8
    if scale >= 1:
        return width, height
    return (max(ratio, round(width * scale / ratio) * ratio),
            max(ratio, round(height * scale / ratio) * ratio))


def build_preview_index(items, tombstones=()):
    """Map fp -> {"rejected", "favorited", "seed"} over PREVIEW items (items[0] is newest)."""
    idx = {}
    for it in items:
        if it.get("preview") is not True:
            continue
        fp = it.get("preview_of") or item_fingerprint(it)
        if not fp:
            continue
        e = idx.setdefault(fp, {"rejected": False, "favorited": False, "seed": it.get("seed")})
        if it.get("favorited"):
            e["favorited"] = True
        if it.get("rejected"):
            e["rejected"] = True
    for fp in tombstones or ():
        e = idx.setdefault(fp, {"rejected": False, "favorited": False, "seed": None})
        e["rejected"] = True
    for e in idx.values():
        if e["favorited"]:
            e["rejected"] = False
    return idx


def should_skip_for_previews(fp, index, skip_rejected, only_favorited):
    """None, "rejected_preview" or "no_favorited_preview" for a FULL-pass cell.

    A cell with no preview at all is never skipped (nothing was previewed to judge).
    """
    if not index or fp not in index:
        return None
    e = index[fp]
    if only_favorited and not e["favorited"]:
        return "no_favorited_preview"
    if skip_rejected and e["rejected"]:
        return "rejected_preview"
    return None


def build_full_fp_set(items):
    """Fingerprints that already have a FULL (non-preview) image; a preview run skips them."""
    out = set()
    for it in items:
        if it.get("preview") is True:
            continue
        for fp in (it.get("base_fp"), item_fingerprint(it)):
            if fp:
                out.add(fp)
    return out


def collect_rejected_preview_fps(rejected_items, existing=()):
    """Union of ``existing`` tombstones and the ``preview_of`` of rejected PREVIEW items (deduped, order kept)."""
    out = list(existing or [])
    seen = set(out)
    for it in rejected_items:
        if it.get("preview") is True:
            fp = it.get("preview_of") or item_fingerprint(it)
            if fp and fp not in seen:
                seen.add(fp)
                out.append(fp)
    return out
