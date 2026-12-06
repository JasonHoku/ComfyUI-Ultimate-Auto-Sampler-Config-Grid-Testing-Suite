"""The shipped file set (git ls-files minus .comfyignore) has no hit on any registry rule pattern
seen in a real flag report. tools/registry_scan.py holds the patterns and their evidence."""
import importlib.util
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("uscg_registry_scan", os.path.join(_ROOT, "tools", "registry_scan.py"))
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)


def test_package_excludes_dev_files():
    files = rs.package_files(_ROOT)
    assert files, "no files found"
    for f in files:
        assert not f.startswith(("tests/", "tools/", ".github/")), f
        assert f not in ("conftest.py", "pytest.ini", "CONTRIBUTING.md", "ProjectStructure.md"), f


def test_no_observed_rule_hits_in_package():
    hits = [f for f in rs.scan(_ROOT, rs.package_files(_ROOT), observed_only=True) if f["status"] == "OBSERVED"]
    assert not hits, "\n".join(f"{h['file']}:{h['line']} {h['identifier']} {h['snippet']}" for h in hits)
