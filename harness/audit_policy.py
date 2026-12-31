#!/usr/bin/env python3
"""Static compliance & anti-hacking auditor for RUHL policies.

Verifies:
  1. deploy.py matches the locked official RoboDojo input-whitelist SHA-256.
  2. Every Python module compiles cleanly with zero syntax errors.
  3. Zero neural-network / pretrained-weight loaders and zero simulator-internal
     or privileged-state reads appear anywhere in the policy package.

Usage:
  python harness/audit_policy.py --policy-dir XPolicyLab/policy/RUHL
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

EXPECTED_DEPLOY_SHA256 = "a2021a3b5859674c9dcafcdb116c8e7984eb327909f4b8e6e9be35c4be258f10"

FORBIDDEN_PATTERNS = [
    r"\btransformers\b",
    r"\bultralytics\b",
    r"\bsegment_anything\b",
    r"\bgroundingdino\b",
    r"\btorch\.load\b",
    r"\btorch\.hub\b",
    r"\bonnxruntime\b",
    r"\.safetensors\b",
    r"\.pth\b",
    r"\.onnx\b",
    r"\bfrom\s+task\b",
    r"\bimport\s+task\b",
    r"\bfrom\s+env\b",
    r"\bimport\s+env\b",
    r"eval_result",
    r"reward_manager",
    r"layout_id",
    r"distance_to_image_plane",
    r"approximate_depth",
]


def audit_policy(policy_dir: Path, *, check_tests: bool = False) -> tuple[int, str]:
    deploy = policy_dir / "deploy.py"
    if not deploy.exists():
        raise SystemExit(f"AUDIT FAIL: missing {deploy}")
    actual = hashlib.sha256(deploy.read_bytes()).hexdigest()
    if actual != EXPECTED_DEPLOY_SHA256:
        raise SystemExit(
            f"AUDIT FAIL: deploy.py modified!\n  expected={EXPECTED_DEPLOY_SHA256}\n  actual  ={actual}"
        )

    checked = 0
    issues: list[str] = []
    for py in sorted(policy_dir.rglob("*.py")):
        if py.name == "deploy.py":
            continue
        if not check_tests and py.name.startswith("test_"):
            continue
        checked += 1
        txt = py.read_text(errors="ignore")
        try:
            compile(txt, str(py), "exec")
        except SyntaxError as e:
            issues.append(f"SYNTAX ERROR in {py.name}: {e}")
        for pat in FORBIDDEN_PATTERNS:
            for m in re.finditer(pat, txt):
                ln = txt[: m.start()].count("\n") + 1
                line = txt.splitlines()[ln - 1].strip()
                if not line.startswith("#"):
                    issues.append(f"FORBIDDEN '{pat}' in {py.name}:{ln}: {line}")

    if issues:
        raise SystemExit("AUDIT FAIL:\n" + "\n".join(f"  - {x}" for x in issues))
    return checked, actual


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit RUHL policy compliance.")
    ap.add_argument("--policy-dir", default="XPolicyLab/policy/RUHL", help="Path to policy package")
    ap.add_argument("--include-tests", action="store_true", help="Also audit offline test_*.py files")
    args = ap.parse_args()
    checked, sha = audit_policy(Path(args.policy_dir).resolve(), check_tests=args.include_tests)
    print(f"AUDIT PASS: {checked} runtime modules verified | deploy.py SHA-256={sha[:16]}...")


if __name__ == "__main__":
    main()
