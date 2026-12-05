"""path_guard: every manifest/request path that is read, copied, linked or deleted stays inside its folder.

Attack inputs: ../ traversal, absolute paths, other drives, UNC paths, sibling-prefix folders, symlinks.
The source-scan tests pin that the HTTP routes actually go through these helpers."""
import importlib.util
import os
import re

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("uscg_path_guard", os.path.join(_ROOT, "path_guard.py"))
pg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pg)


@pytest.fixture
def tree(tmp_path):
    out = tmp_path / "output"
    bench = out / "benchmarks"
    images = bench / "Sess" / "images"
    images.mkdir(parents=True)
    (images / "img_1.webp").write_bytes(b"x")
    (bench / "Other" / "images").mkdir(parents=True)
    (bench / "Other" / "images" / "o.png").write_bytes(b"x")
    (out / "benchmarks-secrets").mkdir()
    (out / "benchmarks-secrets" / "key.txt").write_text("k")
    (tmp_path / "outside.txt").write_text("secret")
    return {"out": str(out), "bench": str(bench), "images": str(images), "tmp": str(tmp_path)}


# --- safe_filename ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["", ".", "..", "../x.png", "..\\x.png", "a/b.png", "C:x.png",
                                 "C:\\Windows\\win.ini", "\\\\server\\share\\x.png", "x\x00.png", None, 5])
def test_safe_filename_rejects(bad):
    assert pg.safe_filename(bad) is None


def test_safe_filename_accepts_plain_names():
    assert pg.safe_filename("img_1.webp") == "img_1.webp"
    assert pg.safe_filename("a b..c.png") == "a b..c.png"


# --- resolve_item_file -----------------------------------------------------------------------
def test_normal_items_resolve(tree):
    url = "/view?filename=img_1.webp&type=output&subfolder=benchmarks/Sess/images"
    p = pg.resolve_item_file(url, tree["images"], tree["out"], tree["bench"])
    assert os.path.normcase(p) == os.path.normcase(os.path.join(tree["images"], "img_1.webp"))
    assert pg.resolve_item_file("./images/img_1.webp", tree["images"], tree["out"], tree["bench"])
    assert pg.resolve_item_file("img_1.webp", tree["images"], tree["out"], tree["bench"])
    enc = "/view?filename=img_1.webp&type=output&subfolder=benchmarks%2FSess%2Fimages"
    assert pg.resolve_item_file(enc, tree["images"], tree["out"], tree["bench"])


def test_another_session_inside_benchmarks_is_allowed(tree):
    url = "/view?filename=o.png&type=output&subfolder=benchmarks/Other/images"
    assert pg.resolve_item_file(url, tree["images"], tree["out"], tree["bench"])


@pytest.mark.parametrize("value", [
    "/view?filename=outside.txt&type=output&subfolder=..",
    "/view?filename=outside.txt&type=output&subfolder=benchmarks/../..",
    "/view?filename=..%2F..%2F..%2Foutside.txt&subfolder=benchmarks/Sess/images",
    "/view?filename=key.txt&subfolder=benchmarks-secrets",        # sibling sharing the name prefix
    "/view?filename=win.ini&subfolder=C:/Windows",                 # absolute subfolder
    "/view?filename=x.png&subfolder=//server/share",               # UNC subfolder
    "/view?filename=x.png&subfolder=\\\\server\\share",
    "./images/../../../outside.txt",
    "/view?filename=&subfolder=benchmarks/Sess/images",
    "/view?filename=C:\\Windows\\win.ini&subfolder=benchmarks",
])
def test_traversal_rejected(tree, value):
    assert pg.resolve_item_file(value, tree["images"], tree["out"], tree["bench"]) is None


def test_bare_absolute_path_is_reduced_to_its_name(tree):
    # A bare value keeps only its last part, so it can only ever name a file in the session folder.
    p = pg.resolve_item_file(os.path.join(tree["tmp"], "outside.txt"), tree["images"], tree["out"], tree["bench"])
    assert os.path.normcase(os.path.dirname(p)) == os.path.normcase(tree["images"])


def test_symlink_out_of_the_folder_is_rejected(tree):
    link = os.path.join(tree["images"], "evil.png")
    try:
        os.symlink(os.path.join(tree["tmp"], "outside.txt"), link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks need developer mode / admin on this machine")
    assert pg.resolve_item_file("evil.png", tree["images"], tree["out"], tree["bench"]) is None
    assert not pg.is_within(link, tree["images"])


# --- item_file_is_safe (save_manifest) -------------------------------------------------------
def test_manifest_write_check(tree):
    assert pg.item_file_is_safe("", tree["out"], tree["bench"])
    assert pg.item_file_is_safe(None, tree["out"], tree["bench"])
    assert pg.item_file_is_safe("/view?filename=a.png&type=output&subfolder=benchmarks/New/images",
                                tree["out"], tree["bench"])
    assert not pg.item_file_is_safe("/view?filename=a.png&subfolder=../..", tree["out"], tree["bench"])
    assert not pg.item_file_is_safe("/view?filename=../../a.png&subfolder=benchmarks", tree["out"], tree["bench"])


# --- is_within -------------------------------------------------------------------------------
def test_is_within_basics(tree):
    assert pg.is_within(tree["images"], tree["bench"])
    assert pg.is_within(tree["bench"], tree["bench"])
    assert not pg.is_within(os.path.join(tree["out"], "benchmarks-secrets"), tree["bench"])
    assert not pg.is_within(tree["tmp"], tree["bench"])
    assert not pg.is_within("", tree["bench"])
    if os.name == "nt":
        other_drive = "Z:\\" if not tree["bench"].upper().startswith("Z") else "Y:\\"
        assert not pg.is_within(other_drive, tree["bench"])
        assert pg.is_within(tree["images"].upper(), tree["bench"].lower())


# --- scan allowlist --------------------------------------------------------------------------
def test_scan_roots(tree, monkeypatch, tmp_path):
    allow = tmp_path / "allow.txt"
    allow.write_text("# comment\n" + os.path.join(tree["tmp"], "datasets") + "  # inline\n\nrelative/ignored\n",
                     encoding="utf-8")
    monkeypatch.setattr(pg, "SCAN_ALLOWLIST_FILE", str(allow))
    monkeypatch.setenv(pg.SCAN_ROOTS_ENV, os.path.join(tree["tmp"], "envroot"))
    roots = pg.scan_roots([tree["out"], None])
    assert pg.scan_path_allowed(os.path.join(tree["out"], "x"), roots)
    assert pg.scan_path_allowed(os.path.join(tree["tmp"], "datasets", "set1"), roots)
    assert pg.scan_path_allowed(os.path.join(tree["tmp"], "envroot"), roots)
    assert not pg.scan_path_allowed(os.path.join(tree["tmp"], "datasets-x"), roots)
    assert not pg.scan_path_allowed(tree["tmp"], roots)
    assert "relative/ignored" not in roots


def test_scan_roots_without_allowlist(tree, monkeypatch):
    monkeypatch.setattr(pg, "SCAN_ALLOWLIST_FILE", os.path.join(tree["tmp"], "missing.txt"))
    monkeypatch.delenv(pg.SCAN_ROOTS_ENV, raising=False)
    assert pg.scan_roots([tree["out"]]) == [tree["out"]]


# --- routes use the guard (source scan) ------------------------------------------------------
def _src(name):
    with open(os.path.join(_ROOT, name), encoding="utf-8") as f:
        return f.read()


def _route_body(src, func):
    m = re.search(r"async def %s\(request\):(.*?)(?=\n@server\.PromptServer|\ndef |\Z)" % func, src, re.S)
    assert m, func
    return m.group(1)


def test_routes_go_through_the_guard():
    src = _src("__init__.py")
    assert "_pg_item_file_is_safe" in _route_body(src, "save_manifest")
    assert "_pg_resolve_item_file" in _route_body(src, "export_favorites")
    for route in ("delete_non_favorites", "delete_rejected"):
        body = _route_body(src, route)
        assert "_session_item_path" in body
        assert "os.path.join(images_dir, filename)" not in body
    assert "_pg_scan_path_allowed" in _route_body(src, "scan_directory_route")
    assert "_pg_is_within(path, base)" in src


def test_overwrite_delete_and_lora_dir_use_the_guard():
    assert "safe_filename(parse_item_file(" in _src("generation_orchestrator.py")
    cb = _src("config_builder_node.py")
    assert cb.count("= _model_data_dir(output_dir, lora_name)") == 2
    assert 'lora_name.replace("/", "_")' not in cb


def test_no_dynamic_module_loading_in_shipped_code():
    for name in ("model_loader.py", "__init__.py"):
        assert "exec_module" not in _src(name), name
