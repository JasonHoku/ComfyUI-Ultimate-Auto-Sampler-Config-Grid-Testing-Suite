"""Builder "Load prompts" backend: config_utils.session_prompt_sources + run_api.read_session_manifest
(GET /configbuilder/session_prompts), and the prompt expansion helpers they share with the Generator."""
import importlib.util
import itertools
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_utils import (  # noqa: E402
    count_prompt_structure, expand_prompt_structure, parse_prompt_input_nested, session_prompt_sources,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PKG = os.path.basename(_ROOT)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(f"{_PKG}.{name}_real_sp", os.path.join(_ROOT, filename))
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = _PKG
    spec.loader.exec_module(mod)
    return mod


run_api = _load("run_api", "run_api.py")


# --------------------------------------------------------------------------- expansion helpers

def _reference_expand(item):
    """Verbatim copy of the recursion that lived inside parse_prompt_input_nested before the hoist."""
    if not isinstance(item, list):
        return [str(item)]
    if not any(isinstance(sub, list) for sub in item):
        return [str(x) for x in item]
    return [", ".join(combo) for combo in itertools.product(*[_reference_expand(sub) for sub in item])]


STRUCTURES = [
    "plain",
    ["a", "b", "c"],
    [["a", "b"], ["1", "2"]],
    ["Photo of", ["a cat", "a dog"], ["in space", ["eating pizza", "sleeping"]]],
    [["only"]],
    [],
    [[]],
    [["a", "b"], []],
    [["a", 2], [None]],
    [[["x", "y"], ["1", "2", "3"]], ["end"]],
]


@pytest.mark.parametrize("structure", STRUCTURES, ids=[json.dumps(s) for s in STRUCTURES])
def test_expansion_matches_the_original_recursion_and_the_count(structure):
    expanded = expand_prompt_structure(structure)
    assert expanded == _reference_expand(structure)
    assert count_prompt_structure(structure) == len(expanded)


@pytest.mark.parametrize("structure", STRUCTURES, ids=[json.dumps(s) for s in STRUCTURES])
@pytest.mark.parametrize("limit", [1, 2, 3, 5, 100])
def test_limited_expansion_is_a_prefix_of_the_full_one(structure, limit):
    assert expand_prompt_structure(structure, limit) == _reference_expand(structure)[:limit]


def test_limit_never_builds_the_whole_product():
    huge = [[str(i) for i in range(50)] for _ in range(12)]  # 50**12 prompts
    assert count_prompt_structure(huge) == 50 ** 12
    first = expand_prompt_structure(huge, 3)
    assert first == [", ".join(["0"] * 11 + [str(i)]) for i in range(3)]


def test_parse_prompt_input_nested_still_behaves():
    assert parse_prompt_input_nested('[["a", "b"], ["1", "2"]]') == ["a, 1", "a, 2", "b, 1", "b, 2"]
    assert parse_prompt_input_nested('["a", "b"]') == ["a", "b"]
    assert parse_prompt_input_nested("my prompt") == ["my prompt"]
    assert parse_prompt_input_nested("") == [""]
    assert parse_prompt_input_nested("[]") == [""]


# --------------------------------------------------------------------------- session_prompt_sources

def _item(pos, fav=False, neg="lowres", config_positive=True, **kw):
    it = {"id": 1, "positive": pos + ", trigger", "negative": neg, "favorited": fav}
    if config_positive:
        it["config_positive"] = pos
        it["config_negative"] = neg
    it.update(kw)
    return it


def _manifest(configs, items=(), meta=None, wrap=False):
    payload = {"configs": configs, "_session_settings": {}} if wrap else configs
    m = {"positive": "", "negative": ""}
    m.update(meta or {})
    m["configs_json"] = json.dumps(payload)
    return {"session_name": "s", "meta": m, "items": list(items)}


def _kinds(result):
    return [s["kind"] for s in result["sources"]]


def test_global_prompts_shared_by_several_configs_are_one_source():
    groups = [["a cat", "a dog"], ["in space", "at sea"]]
    configs = [{"sampler": "euler", "positive": groups, "negative": "blurry", "_prompt_source": "global"},
               {"sampler": "heun", "positive": groups, "negative": "blurry", "_prompt_source": "global"}]
    items = [_item("a dog, at sea", fav=True, neg="blurry"), _item("a cat, in space", neg="blurry"),
             _item("a cat, in space", fav=True, neg="blurry")]
    result = session_prompt_sources(_manifest(configs, items))
    assert _kinds(result) == ["global", "images"]
    src = result["sources"][0]
    assert src["positive_groups"] == groups
    assert src["negative"] == "blurry"
    assert src["configs"] == [1, 2]
    assert src["total"] == 4 and src["truncated"] is False
    assert [p["text"] for p in src["prompts"]] == ["a cat, in space", "a cat, at sea", "a dog, in space", "a dog, at sea"]
    assert src["prompts"][0] == {"text": "a cat, in space", "images": 2, "favorites": 1}
    assert src["prompts"][1] == {"text": "a cat, at sea", "images": 0, "favorites": 0}
    assert src["prompts"][3] == {"text": "a dog, at sea", "images": 1, "favorites": 1}
    assert result["item_count"] == 3 and result["favorite_count"] == 2
    assert len({s["id"] for s in result["sources"]}) == len(result["sources"])


def test_global_first_then_each_distinct_custom_set_with_its_configs():
    configs = [
        {"positive": [["custom one"]], "negative": "n1", "_prompt_source": "custom", "name": "Sweep A"},
        {"positive": [["shared"]], "negative": "", "_prompt_source": "global"},
        {"positive": [["custom one"]], "negative": "n1"},                      # no marker = custom
        {"positive": [["custom one"]], "negative": "another negative", "_prompt_source": "custom"},
    ]
    result = session_prompt_sources(_manifest(configs, wrap=True))
    assert _kinds(result) == ["global", "custom", "custom"]
    assert result["sources"][0]["configs"] == [2]
    assert result["sources"][1]["configs"] == [1, 3]
    assert result["sources"][1]["config_names"] == ["Sweep A"]
    assert result["sources"][1]["negative"] == "n1"
    assert result["sources"][2]["configs"] == [4]


@pytest.mark.parametrize("positive, groups, texts", [
    ("one plain prompt", [["one plain prompt"]], ["one plain prompt"]),
    (["a", "b"], [["a", "b"]], ["a", "b"]),
    ([["a", "b"], ["c"]], [["a", "b"], ["c"]], ["a, c", "b, c"]),
    (["Photo of", ["a cat", "a dog"]], ["Photo of", ["a cat", "a dog"]], ["Photo of, a cat", "Photo of, a dog"]),
])
def test_positive_shapes_become_builder_groups(positive, groups, texts):
    result = session_prompt_sources(_manifest([{"positive": positive, "_prompt_source": "global"}]))
    src = result["sources"][0]
    assert src["positive_groups"] == groups
    assert [p["text"] for p in src["prompts"]] == texts
    # what the picker loads expands, at run time, to exactly the prompts it listed
    assert parse_prompt_input_nested(json.dumps(src["positive_groups"])) == texts


@pytest.mark.parametrize("positive, groups, texts", [
    ('["a", "b"]', [["a", "b"]], ["a", "b"]),                         # a JSON list typed as a string (run API)
    ('[["a", "b"], ["c"]]', [["a", "b"], ["c"]], ["a, c", "b, c"]),
    ('"quoted"', [["quoted"]], ["quoted"]),
    ("'single quoted'", [["single quoted"]], ["single quoted"]),
    ("true", [["True"]], ["True"]),
    ("12", [["12"]], ["12"]),
    ("  spaced text  ", [["spaced text"]], ["spaced text"]),
])
def test_string_positives_are_read_the_way_the_generator_reads_them(positive, groups, texts):
    for manifest in (_manifest([{"positive": positive, "_prompt_source": "custom"}]),
                     _manifest([{"sampler": "euler"}], meta={"positive": positive})):
        src = session_prompt_sources(manifest)["sources"][0]
        assert src["positive_groups"] == groups
        assert [p["text"] for p in src["prompts"]] == texts == parse_prompt_input_nested(positive)
        # and loading those groups into the Builder runs the same prompts again
        assert parse_prompt_input_nested(json.dumps(src["positive_groups"])) == texts


@pytest.mark.parametrize("positive", ["[]", "0", "false", "null", '""', "{}"])
def test_string_positives_that_run_as_a_blank_prompt_offer_nothing(positive):
    assert parse_prompt_input_nested(positive) == [""]
    assert session_prompt_sources(_manifest([{"positive": positive}]))["sources"] == []


def test_a_product_too_large_to_print_is_capped_not_a_crash():
    groups = [["a", "b"]] * 20000                       # 2**20000 prompts: an int json.dumps refuses
    result = session_prompt_sources(_manifest([{"positive": groups, "_prompt_source": "global"}]), max_prompts=4)
    src = result["sources"][0]
    assert src["total"] == 10 ** 15 and src["truncated"] is True and len(src["prompts"]) == 4
    assert len(json.dumps(result)) > 0


def test_absurdly_deep_nesting_skips_that_set_only():
    deep = ["x"]
    for _ in range(5000):
        deep = [deep, ["y"]]
    configs = [{"positive": deep, "_prompt_source": "custom"}, {"positive": "fine", "_prompt_source": "global"},
               {"positive": "also fine", "negative": deep}]
    # handed over already parsed: a JSON file this deep could not even be loaded
    manifest = {"meta": {"configs_json": {"configs": configs}}, "items": [_item("fine")]}
    result = session_prompt_sources(manifest)
    assert _kinds(result) == ["global", "images"]

    shallow = ["x"]
    for _ in range(300):                                # deep, but within what json and the expansion handle
        shallow = [shallow, ["y"]]
    src = session_prompt_sources({"meta": {"configs_json": {"configs": [{"positive": shallow}]}}})["sources"][0]
    assert src["total"] == 1 and src["prompts"][0]["text"] == ", ".join(["x"] + ["y"] * 300)


def test_image_prompts_known_only_in_final_form_are_counted():
    items = [_item("scanned one", config_positive=False), _item("generated"), _item("scanned two", config_positive=False),
             _item("generated", config_positive=False, positive="generated")]
    src = session_prompt_sources({"items": items})["sources"][0]
    assert [p["text"] for p in src["prompts"]] == ["generated", "scanned two, trigger", "scanned one, trigger"]
    assert src["final_prompts"] == 2          # "generated" has its configured prompt on record
    assert session_prompt_sources({"items": [_item("a"), _item("b")]})["sources"][0]["final_prompts"] == 0


def test_negative_option_list_is_kept_as_json_text():
    result = session_prompt_sources(_manifest([{"positive": "p", "negative": ["n1", "n2"]}]))
    assert result["sources"][0]["negative"] == '["n1", "n2"]'
    assert parse_prompt_input_nested(result["sources"][0]["negative"]) == ["n1", "n2"]


def test_node_inputs_are_offered_only_when_a_config_relied_on_them():
    meta = {"positive": "node prompt", "negative": "node negative"}
    with_own = _manifest([{"positive": "own", "_prompt_source": "global"}], meta=meta)
    assert _kinds(session_prompt_sources(with_own)) == ["global"]

    mixed = _manifest([{"positive": "own", "_prompt_source": "custom"}, {"sampler": "euler"}], meta=meta)
    result = session_prompt_sources(mixed)
    assert _kinds(result) == ["custom", "node"]
    assert result["sources"][1]["positive_groups"] == [["node prompt"]]
    assert result["sources"][1]["negative"] == "node negative"


def test_node_input_holding_a_json_structure_is_loaded_as_groups():
    meta = {"positive": '[["a", "b"], ["c"]]', "negative": ""}
    result = session_prompt_sources(_manifest([{"sampler": "euler"}], meta=meta))
    assert result["sources"][0]["kind"] == "node"
    assert result["sources"][0]["positive_groups"] == [["a", "b"], ["c"]]
    assert [p["text"] for p in result["sources"][0]["prompts"]] == ["a, c", "b, c"]


def test_images_source_lists_distinct_prompts_in_generation_order_with_counts():
    # manifests are newest first: "third" was generated last
    items = [_item("third", neg="n2"), _item("second", fav=True), _item("first"), _item("second"),
             _item("first", fav=True), _item("first", fav=True)]
    result = session_prompt_sources({"items": items})
    assert _kinds(result) == ["images"]
    src = result["sources"][0]
    assert src["prompts"] == [{"text": "first", "images": 3, "favorites": 2},
                              {"text": "second", "images": 2, "favorites": 1},
                              {"text": "third", "images": 1, "favorites": 0}]
    assert src["positive_groups"] is None        # the listed prompts are the group (not sent twice)
    assert src["negative"] == "lowres" and src["negative_variants"] == 2
    assert src["total"] == 3 and src["truncated"] is False


def test_images_use_the_configured_prompt_and_fall_back_to_the_final_one():
    items = [_item("scanned", config_positive=False), _item("generated")]
    texts = [p["text"] for p in session_prompt_sources({"items": items})["sources"][0]["prompts"]]
    assert texts == ["generated", "scanned, trigger"]


def test_blank_and_broken_items_are_ignored():
    items = [None, "junk", {"positive": "   "}, {"config_positive": 7, "positive": None}, _item("ok")]
    result = session_prompt_sources({"items": items})
    assert [p["text"] for p in result["sources"][0]["prompts"]] == ["ok"]
    assert result["item_count"] == 3


def test_sources_are_cut_to_max_prompts_but_keep_the_real_total():
    groups = [[f"s{i}" for i in range(10)], [f"t{i}" for i in range(10)]]
    items = [_item(f"p{i}") for i in range(30)]
    result = session_prompt_sources(_manifest([{"positive": groups, "_prompt_source": "global"}], items), max_prompts=7)
    conf, images = result["sources"]
    assert conf["total"] == 100 and conf["truncated"] is True and len(conf["prompts"]) == 7
    assert conf["positive_groups"] == groups                     # the structure itself is never cut
    assert images["total"] == 30 and images["truncated"] is True and len(images["prompts"]) == 7
    assert images["positive_groups"] is None


@pytest.mark.parametrize("manifest", [
    None, [], {}, "text", {"items": "nope", "meta": []},
    {"meta": {"configs_json": "not json"}}, {"meta": {"configs_json": "{}"}},
    {"meta": {"configs_json": json.dumps({"configs": "x"})}}, {"meta": {"configs_json": json.dumps([1, "a", None])}},
    {"meta": {"configs_json": json.dumps([{"positive": []}, {"positive": [[]]}, {"positive": "  "}])}},
])
def test_unusable_manifests_yield_no_sources(manifest):
    result = session_prompt_sources(manifest)
    assert result == {"item_count": 0, "favorite_count": 0, "sources": []}


def test_bare_list_manifest_is_read_as_items():
    result = session_prompt_sources([_item("from an old list manifest")])
    assert _kinds(result) == ["images"]


def test_result_is_json_serialisable():
    configs = [{"positive": [["a", "b"], ["c"]], "negative": ["x", "y"], "_prompt_source": "global"}]
    json.dumps(session_prompt_sources(_manifest(configs, [_item("a, c", fav=True)])))


# --------------------------------------------------------------------------- read_session_manifest

@pytest.fixture
def bench(tmp_path):
    base = tmp_path / "benchmarks"
    (base / "run-1").mkdir(parents=True)
    manifest = _manifest([{"positive": "p", "_prompt_source": "global"}], [_item("p")])
    (base / "run-1" / "manifest.json").write_text(json.dumps(manifest, indent=4), encoding="utf-8")
    (base / "broken").mkdir()
    (base / "broken" / "manifest.json").write_text('{"items": [', encoding="utf-8")
    (base / "empty-dir").mkdir()
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "manifest.json").write_text('{"items": []}', encoding="utf-8")
    return str(base), manifest


def test_reads_a_session_by_name(bench):
    status, data = run_api.read_session_manifest(bench[0], "run-1")
    assert status == 200 and data == bench[1]
    assert _kinds(session_prompt_sources(data)) == ["global", "images"]


@pytest.mark.parametrize("raw", ["", "   ", None, "..", "../", "//", "<>"])
def test_names_empty_after_sanitising_are_400(bench, raw):
    assert run_api.read_session_manifest(bench[0], raw)[0] == 400


@pytest.mark.parametrize("raw", ["../secret", "..\\secret", "run-1/../../secret", "missing", "empty-dir"])
def test_paths_and_unknown_sessions_never_leave_the_benchmarks_folder(bench, raw):
    status, data = run_api.read_session_manifest(bench[0], raw)
    assert status == 404 and "error" in data


def test_half_written_manifest_is_503_so_the_route_retries(bench):
    status, data = run_api.read_session_manifest(bench[0], "broken")
    assert status == 503 and "error" in data


def test_manifest_fetch_route_backend_still_resolves_the_same_way(bench):
    assert run_api.load_manifest_for_fetch(bench[0], "run-1")[0] == 200
    assert run_api.load_manifest_for_fetch(bench[0], "../secret")[0] == 404
    assert run_api.load_manifest_for_fetch(bench[0], "")[0] == 400
