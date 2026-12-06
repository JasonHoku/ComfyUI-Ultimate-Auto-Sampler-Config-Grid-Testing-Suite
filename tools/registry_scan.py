"""Local pre-release scan that mirrors the Comfy Registry's YARA rules as far as they are known.

Comfy-Org's rule source is private. Every pattern below is rebuilt from real registry flag reports
(api.comfy.org/nodes/<pack>/versions?include_status_reason=true), which carry the rule name, the
string identifier and the exact text matched. Rules marked OBSERVED were seen matching that text;
rules marked INFERRED are likely siblings (same rule family, neighbouring identifier numbers).
Refresh the evidence with --refresh-evidence when the registry flags something new.

What gets scanned: exactly what ships, i.e. `git ls-files` minus the .comfyignore patterns
(or every file under --root when pointed at an extracted package). The registry scans ALL file
types, Markdown, YAML and JS included, and comments count, so this does too.

This file is excluded from the package by .comfyignore (it necessarily contains the patterns).

Usage:
    python tools/registry_scan.py                 # scan the package file set of this repo
    python tools/registry_scan.py --root DIR      # scan an extracted node.zip
    python tools/registry_scan.py --all-files     # ignore .comfyignore (see what it hides)
    python tools/registry_scan.py --observed-only # only patterns seen in real reports
    python tools/registry_scan.py --json
Exit code 0 = clean, 1 = findings.
"""
import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys

# (issue_type, identifier, regex, status, note). Regexes are applied per line (and to the whole
# file for multi-line ones, flagged with re.S below). Matching is case-sensitive like YARA's default.
RULES = [
    # --- python_network_operations (T1041) -------------------------------------------------------
    ("python_network_operations", "$http1", r"requests\.(get|post|put|delete|patch|head|request|Session)\(", "OBSERVED", "requests.get("),
    ("python_network_operations", "$http2", r"urllib\.request\.(urlopen|Request|urlretrieve)\(?", "OBSERVED", "urllib.request.urlopen("),
    ("python_network_operations", "$http3", r"\bhttp\.client\b|HTTPConnection\(|HTTPSConnection\(", "INFERRED", "http.client"),
    ("python_network_operations", "$http4", r"\bhttpx\.|\bpycurl\b|\burllib3\.", "INFERRED", "other HTTP clients"),
    ("python_network_operations", "$http5", r"aiohttp\.ClientSession", "OBSERVED", "matched in Markdown prose too"),
    ("python_network_operations", "$socket1", r"socket\.socket\(|socket\.create_connection\(", "INFERRED", "raw sockets"),
    ("python_network_operations", "$socket3", r"\.connect\(", "OBSERVED", "ANY .connect( incl. JS/comments"),
    ("python_network_operations", "$socket4", r"\.bind\(", "OBSERVED", "ANY .bind( incl. JS .bind(this)"),
    ("python_network_operations", "$socket_stage_recv", r"\.send\(", "OBSERVED", "ANY .send( (xhr.send, ws.send, cdp.send)"),
    ("python_network_operations", "$ftp_smtp", r"\bftplib\b|\bsmtplib\b|\bparamiko\b", "INFERRED", "other exfil channels"),
    # --- python_environment_manipulation (T1574.007) ---------------------------------------------
    ("python_environment_manipulation", "$env_read1", r"os\.environ\[", "OBSERVED", "os.environ["),
    ("python_environment_manipulation", "$env_read2", r"os\.environ\.get\(", "OBSERVED", "os.environ.get( (60 hits across packs)"),
    ("python_environment_manipulation", "$env_read3", r"os\.getenv\(", "OBSERVED", "os.getenv("),
    ("python_environment_manipulation", "$env_mod1", r"os\.environ\[[^\]]+\]\s*=", "OBSERVED", "os.environ[...] ="),
    ("python_environment_manipulation", "$env_mod2", r"os\.putenv\(|os\.environ\.(update|setdefault|pop)\(|os\.unsetenv\(", "INFERRED", "env writes"),
    ("python_environment_manipulation", "$env_iter", r"os\.environ\.(items|keys|values|copy)\(|dict\(os\.environ\)", "INFERRED", "env dump"),
    ("python_environment_manipulation", "$proc_env1", r"subprocess\.(Popen|run|call|check_output)\(.*\benv=", "OBSERVED", "subprocess with env= (plain calls were not reported under this id)"),
    # --- python_command_injection_risk (T1059.004) -----------------------------------------------
    ("python_command_injection_risk", "$subprocess_run_direct", r"subprocess\.run\(", "OBSERVED", ""),
    ("python_command_injection_risk", "$subprocess_popen_direct", r"subprocess\.Popen\(", "OBSERVED", ""),
    ("python_command_injection_risk", "$subprocess_other_direct", r"subprocess\.(call|check_call|check_output|getoutput|getstatusoutput)\(", "INFERRED", ""),
    ("python_command_injection_risk", "$os_system_direct", r"os\.(system|popen|exec[lv]p?e?|spawn[lv]p?e?)\(", "INFERRED", "rule text names os.system"),
    ("python_command_injection_risk", "$asyncio_subprocess", r"create_subprocess_(exec|shell)\(", "INFERRED", ""),
    # --- python_dynamic_execution (T1059.006) ----------------------------------------------------
    ("python_dynamic_execution", "$eval_direct", r"(?<![\w.])eval\((?!\))", "OBSERVED", "eval( + an argument, even inside a string; prose 'eval()' passed in 1.23.1"),
    ("python_dynamic_execution", "$exec_direct", r"(?<![\w.])exec\((?!\))", "OBSERVED", "exec( + an argument; prose 'exec()' passed in 1.23.1"),
    ("python_dynamic_execution", "$eval_builtins", r"builtins\.(eval|exec)|__builtins__", "INFERRED", ""),
    ("python_dynamic_execution", "$exec_method", r"\.exec_module\(", "INFERRED", "_method = medium confidence; JS regex .exec( excluded"),
    # --- python_bytecode_manipulation (T1027) ----------------------------------------------------
    ("python_bytecode_manipulation", "$compile_exec_direct", r"compile\(.*?[\"'](exec|eval|single)[\"']", "OBSERVED", ""),
    ("python_bytecode_manipulation", "$import_func_direct", r"__import__\(", "OBSERVED", ""),
    ("python_bytecode_manipulation", "$marshal", r"marshal\.loads?\(|types\.CodeType\(|\.co_code\b", "INFERRED", ""),
    ("python_bytecode_manipulation", "$importlib_dynamic", r"importlib\.import_module\(|spec_from_file_location\(", "INFERRED", ""),
    # --- others seen in reports ------------------------------------------------------------------
    ("python_anti_debugging", "$getframe", r"sys\._getframe\(", "OBSERVED", ""),
    ("python_anti_debugging", "$trace", r"sys\.settrace\(|sys\.gettrace\(|IsDebuggerPresent", "INFERRED", ""),
    ("imports_cryptography_py", "$import1", r"cryptography|CRYPTOGRAPHY", "OBSERVED", "the bare WORD, anywhere"),
    ("python_sensitive_file_access", "$pathlib3", r"Path\([^)]*\)\.read_bytes\(\)", "OBSERVED", ""),
    ("python_sensitive_file_access", "$sensitive_paths", r"\.ssh[/\\]|id_rsa|\.aws[/\\]credentials|Login Data|Local State|/etc/passwd|/etc/shadow|\.git-credentials|wallet\.dat", "INFERRED", "credential stores"),
    ("contains_blacklisted_url", "$blacklisted_url", r"://(drive\.google\.com|pastebin\.com|transfer\.sh|discord(app)?\.com/api/webhooks|api\.telegram\.org|ngrok\.io|bit\.ly)", "OBSERVED", "drive.google.com seen; rest INFERRED"),
    ("python_url_command_execution", "$media_subprocess_list_direct", r"\[\s*[\"'](ffmpeg|ffprobe|yt-dlp|youtube-dl|curl|wget|aria2c)[\"']", "OBSERVED", "tool argv lists"),
    ("python_pip_install", "$pip_runtime", r"pip[\"']?\s*,\s*[\"']install|pip install|pip\.main\(", "INFERRED", "runtime pip install (registry policy)"),
    ("python_obfuscation", "$b64_exec", r"(exec|eval)\(\s*(base64|codecs|zlib|bytes\.fromhex)", "INFERRED", "decode-then-run"),
]

# Socket identifiers only fired in combination: test_phone_dashboard.py (1.24.0) was reported for
# $socket4 + $socket_stage_recv together, while a lone ".connect(" comment in logic_utils.js shipped
# in 1.23.1 (passed) and 1.24.0 without being reported. So they count only when >= 2 distinct
# socket identifiers occur in the same file; a single one is listed as a NOTE.
SOCKET_IDS = {"$socket1", "$socket3", "$socket4", "$socket_stage_recv"}

TEXT_EXT_SKIP = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".mp4", ".webm", ".woff", ".woff2", ".ttf",
                 ".zip", ".safetensors", ".pt", ".bin", ".pyc"}


def load_comfyignore(root):
    pats = []
    p = os.path.join(root, ".comfyignore")
    if os.path.isfile(p):
        with open(p, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    pats.append(line)
    return pats


def ignored(rel, pats):
    rel = rel.replace("\\", "/")
    parts = rel.split("/")
    for pat in pats:
        anchored = pat.startswith("/")
        pat = pat.strip("/") if pat.endswith("/") or anchored else pat
        is_dir = pat.endswith("/") or "/" not in pat and pat in parts[:-1]
        if anchored or "/" in pat:
            if rel == pat or rel.startswith(pat + "/") or fnmatch.fnmatch(rel, pat):
                return True
        else:
            if any(fnmatch.fnmatch(seg, pat) for seg in parts):
                return True
        if is_dir and pat in parts[:-1]:
            return True
    return False


def package_files(root, all_files=False):
    try:
        out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True).stdout
        files = [l for l in out.splitlines() if l]
    except Exception:
        files = []
        for d, _, fs in os.walk(root):
            if ".git" in d.split(os.sep):
                continue
            for f in fs:
                files.append(os.path.relpath(os.path.join(d, f), root).replace("\\", "/"))
    if all_files:
        return files
    pats = load_comfyignore(root)
    return [f for f in files if not ignored(f, pats)]


def scan(root, files, observed_only=False):
    rules = [(t, i, re.compile(rx), st, n) for t, i, rx, st, n in RULES if not observed_only or st == "OBSERVED"]
    findings = []
    for rel in files:
        if os.path.splitext(rel)[1].lower() in TEXT_EXT_SKIP:
            continue
        path = os.path.join(root, rel)
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            continue
        if b"\x00" in data[:4096]:
            continue
        text = data.decode("utf-8", errors="replace")
        for ln, line in enumerate(text.splitlines(), 1):
            for t, ident, rx, st, note in rules:
                m = rx.search(line)
                if m:
                    findings.append({"file": rel, "line": ln, "issue_type": t, "identifier": ident,
                                     "status": st, "match": m.group(0), "snippet": line.strip()[:160]})
    by_file = {}
    for f in findings:
        if f["identifier"] in SOCKET_IDS:
            by_file.setdefault(f["file"], set()).add(f["identifier"])
    for f in findings:
        if f["identifier"] in SOCKET_IDS and len(by_file[f["file"]]) < 2:
            f["status"] = "NOTE"
    return findings


def refresh_evidence(packs, out_path):
    """Fetch flag reports for the given packs and write identifier -> matched text counts."""
    import collections
    import urllib.request as ur
    cat = collections.defaultdict(collections.Counter)
    for pack in packs:
        url = f"https://api.comfy.org/nodes/{pack}/versions?include_status_reason=true"
        try:
            vs = json.load(ur.urlopen(url, timeout=60))
        except Exception as e:
            print(f"  {pack}: {e}")
            continue
        for v in vs if isinstance(vs, list) else []:
            try:
                items = json.loads(v.get("status_reason") or "")
            except ValueError:
                continue
            for it in items if isinstance(items, list) else []:
                if not isinstance(it, dict):
                    continue
                meta = it.get("metadata") or {}
                for y in meta.get("yara_matches") or []:
                    for s in y.get("strings", []):
                        for ins in s.get("instances", []):
                            md = ins.get("matched_data") or ins.get("plaintext")
                            if md:
                                cat[f"{it.get('issue_type')} {s['identifier']}"][md[:80]] += 1
                if not meta.get("yara_matches"):
                    for p in meta.get("matched_patterns") or []:
                        cat[f"{it.get('issue_type')} {p}"]["~" + (it.get("line_snippet") or "")[:80]] += 1
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({k: dict(c.most_common(10)) for k, c in sorted(cat.items())}, f, indent=1)
    known = {f"{t} {i}" for t, i, *_ in RULES}
    new = sorted(k for k in cat if k not in known)
    print(f"Wrote {out_path}: {len(cat)} identifiers, {len(new)} not in RULES yet:")
    for k in new:
        print("   ", k, list(cat[k])[:3])


DEFAULT_EVIDENCE_PACKS = [
    "ultimate-auto-sampler-config-grid-testing-suite", "comfyui-uscg-distributed", "comfyui-kjnodes",
    "rgthree-comfy", "comfyui-impact-pack", "comfyui-videohelpersuite", "comfyui-easy-use", "comfyui-manager",
    "comfyui-crystools", "comfyui-inspire-pack", "comfyui-reactor", "comfyui-ollama", "comfyui-art-venture",
    "comfyui-mixlab-nodes", "comfyui-griptape", "comfyui-copilot", "comfyui-logicutils", "fathom-node-pack",
    "warppipe", "comfyui-visual-suite", "was-node-suite-comfyui",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--all-files", action="store_true")
    ap.add_argument("--observed-only", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--refresh-evidence", nargs="*", metavar="PACK")
    args = ap.parse_args()

    if args.refresh_evidence is not None:
        refresh_evidence(args.refresh_evidence or DEFAULT_EVIDENCE_PACKS,
                         os.path.join(os.path.dirname(os.path.abspath(__file__)), "registry_scan_evidence.json"))
        return 0

    files = package_files(args.root, args.all_files)
    findings = scan(args.root, files, args.observed_only)
    if args.json:
        print(json.dumps({"files_scanned": len(files), "findings": findings}, indent=1))
    else:
        for f in findings:
            print(f"{f['file']}:{f['line']}  {f['issue_type']} {f['identifier']} [{f['status']}]  {f['match']!r}\n    {f['snippet']}")
        n = {k: sum(1 for f in findings if f["status"] == k) for k in ("OBSERVED", "INFERRED", "NOTE")}
        print(f"\n{len(files)} files scanned: {n['OBSERVED']} OBSERVED, {n['INFERRED']} INFERRED, "
              f"{n['NOTE']} NOTE (a lone socket-style call; never flagged on its own so far).")
    return 1 if any(f["status"] != "NOTE" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
