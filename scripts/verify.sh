#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/6] Checking zero hosted CI workflows..."
if [ -d ".github/workflows" ] && [ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]; then
  echo "ERROR: .github/workflows must not exist in local-CI repo" >&2
  exit 1
fi
if git ls-files -- .github/workflows/ .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md '*.DONE' '*.log' '*.dta' 'target/*' '*__pycache__/*' | grep .; then
  echo "Tracked workflow, runner or generated output" >&2
  exit 1
fi
git diff --check
git diff --cached --check

echo "[2/6] Running zero-leakage and library purity checks..."
python3 - <<'PY'
import pathlib
import re
import sys
import subprocess

root = pathlib.Path(".").resolve()
forbidden = [
    "/" + "Us" + "ers/",
    "/" + "Vol" + "umes/",
    "dul" + "alm4",
    "dul" + "alm5",
    "mac" + "mini",
    "agent" + "box",
    "rat" + "na",
    "mddeluair" + "hossen",
]
email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
skip_dirs = {".git", "target", "__pycache__", ".venv", ".ruff_cache"}

paths = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
for name in paths.decode().split("\0"):
    path = root / name
    if any(part in skip_dirs for part in path.parts):
        continue
    if not path.is_file():
        continue
    if path.stat().st_size > 3_000_000:
        sys.exit(f"file too large: {path.name}")
    if path.suffix in {".png", ".jpg", ".bin", ".o"}:
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    rel = path.relative_to(root).as_posix()
    for pat in forbidden:
        if pat in text:
            print(f"LEAKAGE ERROR: found forbidden pattern in {rel}", file=sys.stderr)
            sys.exit(1)
    for m in email_re.finditer(text):
        addr = m.group(0)
        if not addr.endswith("users.noreply.github.com"):
            print(f"LEAKAGE ERROR: unexpected email {addr} in {rel}", file=sys.stderr)
            sys.exit(1)

core_src = root / "crates" / "resadeq-core" / "src"
bad_tokens = [
    ".un" + "wrap(",
    ".ex" + "pect(",
    "pan" + "ic!(",
    "to" + "do!(",
    "unimple" + "mented!(",
    "unsa" + "fe",
]
for rs in core_src.rglob("*.rs"):
    content = rs.read_text(encoding="utf-8")
    for tok in bad_tokens:
        if tok == "unsa" + "fe" and rs.name == "lib.rs":
            cleaned = content.replace("#![forbid(unsafe_code)]", "")
            if tok in cleaned:
                print(f"PURITY ERROR: '{tok}' found in {rs}", file=sys.stderr)
                sys.exit(1)
        elif tok in content:
            print(f"PURITY ERROR: '{tok}' found in {rs}", file=sys.stderr)
            sys.exit(1)
PY

echo "[3/6] Checking Rust formatting (cargo fmt)..."
cargo fmt --all -- --check

echo "[4/6] Running Rust clippy (-D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running Rust release tests..."
cargo test --workspace --release

echo "[6/6] Running Python lint, live benchmarks (--check), and parity assertions..."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/target/uv-cache}"
if [ -x /tmp/sota-venv/bin/python ]; then
  python_cmd=(/tmp/sota-venv/bin/python)
elif python3 -c 'import numpy, scipy' >/dev/null 2>&1; then
  python_cmd=(python3)
else
  python_cmd=(uv run --with numpy --with scipy python3)
fi
uvx --python "$("${python_cmd[@]}" -c 'import sys; print(sys.executable)')" ruff check --no-cache benchmarks/
"${python_cmd[@]}" benchmarks/run_benchmarks.py --check
echo "All verification gates PASSED."
