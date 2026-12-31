#!/usr/bin/env bash
# Local monotonic verification gate for RUHL workers before probing or merging.
#
# Usage:
#   bash harness/gate_check.sh                  # Full audit + pytest + ruff + hygiene
#   bash harness/gate_check.sh plug_key.py      # Also enforce single-module file ownership

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

python_bin="${PYTHON:-python3}"
owned_module="${1:-}"

echo "[1/4] Checking temporary probe directory hygiene..."
if find . -maxdepth 2 -type d -name "probe_*" | grep -q .; then
  echo "GATE FAIL: remove temporary probe_* directories before committing:" >&2
  find . -maxdepth 2 -type d -name "probe_*" >&2
  exit 1
fi

echo "[2/4] Running static anti-hacking & deploy.py SHA-256 audit..."
"$python_bin" harness/audit_policy.py --policy-dir XPolicyLab/policy/RUHL

echo "[3/4] Running offline geometry & regression unit tests..."
PYTHONDONTWRITEBYTECODE=1 "$python_bin" -m pytest -p no:cacheprovider -q XPolicyLab/policy/RUHL/

echo "[4/4] Running linter and ownership checks..."
if command -v ruff >/dev/null 2>&1; then
  ruff check XPolicyLab/policy/RUHL/ harness/
else
  echo "ruff not found in PATH; skipping lint step."
fi

if [ -n "$owned_module" ]; then
  mod_base="${owned_module%.py}"
  changed="$(git diff --name-only HEAD)"
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    case "$f" in
      "XPolicyLab/policy/RUHL/${mod_base}.py"|"XPolicyLab/policy/RUHL/test_"*".py")
        ;;
      *)
        echo "GATE FAIL: file ownership violation (owned=${mod_base}.py): $f" >&2
        exit 1
        ;;
    esac
  done <<< "$changed"
  echo "File ownership verified for ${mod_base}.py."
fi

echo "GATE PASS: all local checks succeeded."
