#!/usr/bin/env python3
"""Audited live Isaac Sim closed-loop probe for RUHL coding-agent workers.

Enforces:
  1. Static compliance audit (deploy.py locked SHA-256, zero pretrained weights,
     zero simulator-internal or privileged-state reads).
  2. Isolated per-GPU runtime directory to prevent concurrent workers colliding.
  3. Returns ONLY public RGB camera frames (head, left_wrist, right_wrist),
     the policy's own policy.log, and official RoboDojo episode scores. Never
     exposes env/task/reward source code or privileged ground-truth state.

Configure your RoboDojo workspace via CLI flags or environment variables:
  ROBODOJO_ROOT     Path to your official RoboDojo checkout (with Assets/, env/, etc.)
  RUHL_LIVE_ROOT    Base directory for per-GPU isolated runtime directories
  RUHL_LAUNCH_SH    Path to your RoboDojo launch script accepting:
                    <gpu> <port> <tag> <task> <seed> <eval_num> <nenv>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from audit_policy import audit_policy

NENV1_TASKS = {
    "press_by_number",
    "fill_egg_holder",
    "store_laptop_and_headphones",
    "store_laptop_and_headphones_random",
    "make_toast",
    "make_toast_random",
}


def ensure_live_dir(robodojo_root: Path, live_root: Path, launch_script: Path, gpu: int) -> Path:
    dst = live_root / f"ruhl_live_g{gpu}"
    if not dst.exists():
        dst.mkdir(parents=True, exist_ok=True)
        for name in (
            "Assets",
            "sim-deps",
            "src",
            "task",
            "third_party",
            "utils",
            "env",
            "env_cfg",
            "bin",
            "run_sim.py",
        ):
            s = robodojo_root / name
            d = dst / name
            if s.exists() and not d.exists():
                os.symlink(str(s), str(d))
        (dst / "XPolicyLab").mkdir(exist_ok=True)
        if (robodojo_root / "XPolicyLab").exists():
            for item in (robodojo_root / "XPolicyLab").iterdir():
                if item.name == "policy":
                    continue
                d = dst / "XPolicyLab" / item.name
                if not d.exists():
                    os.symlink(str(item), str(d))
        (dst / "XPolicyLab" / "policy").mkdir(exist_ok=True)
        sh_path = dst / "launch_live.sh"
        sh_path.write_text(launch_script.read_text())
        os.chmod(sh_path, 0o755)
    return dst


def extract_diagnostics(
    live_dir: Path, task: str, tag: str, seed: int, out_dir: Path, policy_name: str = "RUHL"
) -> dict:
    import cv2
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    ddir = (
        live_dir
        / "eval_result"
        / "RoboDojo"
        / task
        / policy_name
        / "arx_x5"
        / f"{seed}_ckpt_name=no-checkpoint,action_type=joint"
        / tag
    )
    log_path = live_dir / "logs" / tag / "policy.log"
    rf = ddir / "_result.json"
    if not rf.exists():
        raise SystemExit(f"LIVE PROBE ERROR: missing {rf}; check {live_dir}/logs/{tag}/sim.log")

    det = json.loads(rf.read_text()).get("details", {})
    ordered = sorted(det.items(), key=lambda kv: int(kv[0]))
    n = len(ordered)
    succs = [int(k) for k, v in ordered if v.get("success")]
    fails = [int(k) for k, v in ordered if not v.get("success")]
    scores = [round(100.0 * float(v.get("score", 0.0)), 1) for _, v in ordered]
    mean_score = sum(scores) / max(1, n)

    def find_vid(ep: int, cam: str) -> str | None:
        for pat in (f"{ddir}/episode_{ep:07d}_{cam}*.mp4", f"{ddir}/episode_{ep}_{cam}*.mp4"):
            m = sorted(glob.glob(pat))
            if m:
                return m[0]
        return None

    def read_at(path: str | None, frac: float, size: tuple[int, int] | None = None):
        if not path:
            s = size or (320, 240)
            return np.zeros((s[1], s[0], 3), np.uint8)
        cap = cv2.VideoCapture(path)
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        idx = min(total - 1, max(0, int(round((total - 1) * frac))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            s = size or (320, 240)
            return np.zeros((s[1], s[0], 3), np.uint8)
        return cv2.resize(fr, size) if size else fr

    def frame_count(path: str | None) -> int:
        if not path:
            return 0
        cap = cv2.VideoCapture(path)
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return tot

    # 1. Overview contact sheet: 1 passing episode + up to 3 failing episodes
    picked: list[tuple[str, int]] = []
    if succs:
        picked.append(("SUCC", succs[0]))
    for ep in fails[:3]:
        picked.append(("FAIL", ep))
    rows = []
    for kind, ep in picked:
        vh = find_vid(ep, "cam_head")
        vl = find_vid(ep, "cam_left_wrist")
        vr = find_vid(ep, "cam_right_wrist")
        tot = frame_count(vh)
        sc = det[str(ep)]["score"] * 100.0
        panels = [
            (read_at(vh, 0.00, (320, 240)), "H 0%"),
            (read_at(vh, 0.25, (320, 240)), "H 25%"),
            (read_at(vh, 0.55, (320, 240)), "H 55%"),
            (read_at(vh, 0.98, (320, 240)), "H 98%"),
            (read_at(vl, 0.35, (320, 240)), "LW 35%"),
            (read_at(vr, 0.55, (320, 240)), "RW 55%"),
        ]
        imgs = []
        for img, lbl in panels:
            cv2.putText(img, lbl, (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            imgs.append(img)
        row = np.hstack(imgs)
        cv2.putText(
            row,
            f"{task} {kind} ep{ep} score={sc:.0f} frames={tot}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        rows.append(row)
    if rows:
        cv2.imwrite(str(out_dir / "contact_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 2. 8-timestamp x 3-camera timeline + full-res RGB key frames for first failure
    if fails:
        fep = fails[0]
        vh = find_vid(fep, "cam_head")
        vl = find_vid(fep, "cam_left_wrist")
        vr = find_vid(fep, "cam_right_wrist")
        fracs = [0.00, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 0.98]
        cam_rows = []
        for cname, vpath in (("H", vh), ("LW", vl), ("RW", vr)):
            strip = []
            for fr in fracs:
                im = read_at(vpath, fr, (240, 180))
                cv2.putText(im, f"{cname} {int(fr * 100)}%", (4, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                strip.append(im)
            cam_rows.append(np.hstack(strip))
        cv2.imwrite(str(out_dir / f"ep{fep}_timeline.jpg"), np.vstack(cam_rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        for lbl, vpath, fr in [
            ("head_00", vh, 0.00),
            ("head_50", vh, 0.50),
            ("head_98", vh, 0.98),
            ("lw_35", vl, 0.35),
            ("lw_65", vl, 0.65),
            ("rw_35", vr, 0.35),
            ("rw_65", vr, 0.65),
        ]:
            if vpath:
                cv2.imwrite(str(out_dir / f"ep{fep}_{lbl}.png"), read_at(vpath, fr, None))

    ep_summary = [f"ep{int(k)}={v['score'] * 100:.0f}/{frame_count(find_vid(int(k), 'cam_head'))}f" for k, v in ordered]
    lines = [
        f"TASK: {task} | N={n} | SUCC={len(succs)}/{n} ({100.0 * len(succs) / max(1, n):.1f}%) | MEAN={mean_score:.2f}",
        f"HIST: {dict(sorted(Counter(scores).items()))}",
        "PER_EP: " + " ".join(ep_summary),
    ]
    if log_path.exists():
        raw = log_path.read_text(errors="ignore").splitlines()
        lines.append(f"\nPOLICY.LOG ({len(raw)} lines; first 60 + last 100):")
        lines.extend(raw[:60])
        if len(raw) > 160:
            lines.append("... [omitted] ...")
            lines.extend(raw[-100:])
        elif len(raw) > 60:
            lines.extend(raw[60:])
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return {
        "n": n,
        "succ": len(succs),
        "sr": round(100.0 * len(succs) / max(1, n), 1),
        "mean": round(mean_score, 2),
        "per_ep": ep_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audited live Isaac Sim closed-loop probe for RUHL.")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--eval-num", type=int, default=3)
    ap.add_argument("--nenv", type=int, default=0, help="0 = auto (1 for articulated tasks, else min(eval_num, 10))")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port-base", type=int, default=25970)
    ap.add_argument("--policy-dir", default="XPolicyLab/policy/RUHL")
    ap.add_argument("--policy-name", default="RUHL")
    ap.add_argument("--robodojo-root", default=os.environ.get("ROBODOJO_ROOT", ""))
    ap.add_argument("--live-root", default=os.environ.get("RUHL_LIVE_ROOT", "/tmp/ruhl_live"))
    ap.add_argument("--launch-script", default=os.environ.get("RUHL_LAUNCH_SH", ""))
    ap.add_argument("--out-dir", default="probe_out")
    args = ap.parse_args()

    if not args.robodojo_root or not args.launch_script:
        raise SystemExit("Please pass --robodojo-root and --launch-script (or set ROBODOJO_ROOT and RUHL_LAUNCH_SH).")

    policy_dir = Path(args.policy_dir).resolve()
    audit_policy(policy_dir)

    nenv = 1 if args.task in NENV1_TASKS else (args.nenv if args.nenv > 0 else min(args.eval_num, 10))
    live_dir = ensure_live_dir(Path(args.robodojo_root).resolve(), Path(args.live_root).resolve(), Path(args.launch_script).resolve(), args.gpu)

    dst_policy = live_dir / "XPolicyLab" / "policy" / args.policy_name
    if dst_policy.exists():
        shutil.rmtree(dst_policy)
    shutil.copytree(policy_dir, dst_policy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))

    port = args.port_base + args.gpu
    tag = f"probe-g{args.gpu}-{args.task}-s{args.seed}"
    base = (
        live_dir
        / "eval_result"
        / "RoboDojo"
        / args.task
        / args.policy_name
        / "arx_x5"
        / f"{args.seed}_ckpt_name=no-checkpoint,action_type=joint"
    )
    shutil.rmtree(base / tag, ignore_errors=True)
    shutil.rmtree(live_dir / "logs" / tag, ignore_errors=True)

    t0 = time.time()
    rc = subprocess.call(
        ["bash", str(live_dir / "launch_live.sh"), str(args.gpu), str(port), tag, args.task, str(args.seed), str(args.eval_num), str(nenv)]
    )
    dt = time.time() - t0
    if rc != 0:
        print(f"LIVE PROBE FAILED rc={rc} dt={dt:.1f}s", file=sys.stderr)
        for p in (live_dir / "logs" / tag / "policy.log", live_dir / "logs" / tag / "sim.log"):
            if p.exists():
                print(f"=== TAIL {p.name} ===", file=sys.stderr)
                print("\n".join(p.read_text(errors="ignore").splitlines()[-40:]), file=sys.stderr)
        sys.exit(rc)

    out_dir = Path(args.out_dir).resolve()
    res = extract_diagnostics(live_dir, args.task, tag, args.seed, out_dir, policy_name=args.policy_name)
    print(f"LIVE PROBE OK ({dt:.1f}s) | {args.task} | {res['succ']}/{res['n']} SR={res['sr']:.1f}% MEAN={res['mean']:.2f}")
    print("PER_EP:", " ".join(res["per_ep"]))
    print(f"DIAG SAVED IN: {out_dir} (summary.txt, contact_sheet.jpg, ep*_timeline.jpg, ep*_*.png)")


if __name__ == "__main__":
    main()
