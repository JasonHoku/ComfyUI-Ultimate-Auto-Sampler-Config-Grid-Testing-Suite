"""Path containment for every file path that comes from a request or a manifest.

Manifests are written by the dashboard over HTTP, so an item's "file" value is untrusted input.
Everything that reads, copies, links or deletes a file named by a manifest or a request goes
through this module. Pure stdlib, no ComfyUI imports, so it is unit-tested directly.
"""
import os
from urllib.parse import parse_qs

SCAN_ALLOWLIST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_allowlist.txt")
SCAN_ROOTS_ENV = "USCG_SCAN_ROOTS"


def is_within(path, base):
    """True when *path* is *base* or inside it, after resolving symlinks, case-insensitive on Windows.

    Uses commonpath, so a sibling folder that only shares a name prefix ("images-x" vs "images")
    and a path on another drive are both rejected.
    """
    if not path or not base:
        return False
    try:
        real_path = os.path.normcase(os.path.realpath(path))
        real_base = os.path.normcase(os.path.realpath(base))
        return os.path.commonpath([real_path, real_base]) == real_base
    except (ValueError, OSError):
        return False


def safe_filename(name):
    """A bare file name, or None. Rejects separators, drive letters, '..', NUL and empty names."""
    if not isinstance(name, str) or not name:
        return None
    if "/" in name or "\\" in name or ":" in name or "\x00" in name:
        return None
    if name in (".", ".."):
        return None
    return name


def parse_item_file(file_value):
    """Split a manifest item's "file" into (filename, subfolder). Values are NOT validated here."""
    if not isinstance(file_value, str) or not file_value:
        return "", ""
    if file_value.startswith("/view?") or "filename=" in file_value:
        query = file_value.split("?", 1)[1] if "?" in file_value else file_value
        params = parse_qs(query)
        return params.get("filename", [""])[0], params.get("subfolder", [""])[0]
    if file_value.startswith("./images/"):
        return file_value[len("./images/"):], ""
    return os.path.basename(file_value.replace("\\", "/")), ""


def resolve_item_file(file_value, images_dir, output_dir, allowed_root):
    """Absolute path of a manifest item's file, or None when it would land outside *allowed_root*.

    A subfolder is resolved under *output_dir* (that is what ComfyUI's /view does); no subfolder
    means the session's *images_dir*. The file name must be a bare name.
    """
    filename, subfolder = parse_item_file(file_value)
    filename = safe_filename(filename)
    if not filename:
        return None
    if subfolder:
        folder = os.path.join(output_dir, subfolder)
    else:
        folder = images_dir
    candidate = os.path.join(folder, filename)
    if not is_within(candidate, allowed_root):
        return None
    return candidate


def item_file_is_safe(file_value, output_dir, allowed_root):
    """For manifest writes: an item with no file is fine; a file must resolve inside *allowed_root*."""
    if file_value in (None, ""):
        return True
    return resolve_item_file(file_value, os.path.join(allowed_root, "_"), output_dir, allowed_root) is not None


def scan_roots(default_roots):
    """Folders the directory scanner may read: ComfyUI's own folders plus a local allowlist.

    The allowlist is set on the machine itself (the USCG_SCAN_ROOTS environment variable, or
    scan_allowlist.txt next to this file, one absolute folder per line, '#' comments). No HTTP
    route writes either, so a network client cannot widen what the scanner reads.
    """
    roots = [r for r in default_roots if r]
    env = os.environ.get(SCAN_ROOTS_ENV, "")
    roots += [p.strip() for p in env.split(os.pathsep) if p.strip()]
    try:
        with open(SCAN_ALLOWLIST_FILE, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line:
                    roots.append(line)
    except OSError:
        pass
    return [r for r in roots if os.path.isabs(r)]


def scan_path_allowed(path, roots):
    return any(is_within(path, r) for r in roots)
