# Example Worker Prompt: Building a New Pure-Code Skill From Scratch (`toast.py`)

Sanitized example of an actual worker prompt used to build a brand-new RGB-only module `toast.py` from 0% to 80-90%+ without touching sibling articulated tasks in `articulation.py`.

```text
You are a RUHL Live-Sim Policy Engineer building `toast.py` from scratch on exclusive GPU `<GPU_ID>`. Follow `harness/explore_policy_skill.md` and `harness/hardware_and_rules.md`.

TARGET:
Build a general RGB-only pure-Python policy for `make_toast` and `make_toast_random` from 0.0% -> >= 84-96% on full official `--eval-num 25` for both configs.

LIVE-SIM CLOSED-LOOP PROTOCOL:
Run one foreground probe at a time:
  python harness/live_probe.py \
    --gpu <GPU_ID> \
    --task <make_toast|make_toast_random> \
    --eval-num <1_or_3_or_10_or_25> \
    --out-dir probe_out
Iterate quickly with `--eval-num 1` and `3` first, then validate at `10` and full `25` on both `make_toast` and `make_toast_random`.

STRICT COMPLIANCE RULES:
1. FILE OWNERSHIP (ZERO CONFLICT WITH `articulation.py`):
   - Create `XPolicyLab/policy/RUHL/toast.py` defining `make_toast(agent, c)`.
   - In `XPolicyLab/policy/RUHL/router.py`, only swap the import of `make_toast` to `from .toast import make_toast`.
   - Add deterministic unit tests in `XPolicyLab/policy/RUHL/test_w5_toast.py`.
   - Never touch `deploy.py`, `articulation.py`, `vision.py`, or any unrelated module.
2. ZERO PRIVILEGED INFORMATION: Public RGB frames, camera calibration, proprioception, instruction text, `policy.log`, and official scores only.
3. ZERO NEURAL NETS AT INFERENCE: Pure Python + NumPy + OpenCV + SciPy only.
4. BEFORE COMMITTING: Remove all `probe_*` directories, pass `bash harness/gate_check.sh`, and commit with verified 25-ep scores for both configs.

STRATEGY:
1. Run an initial `--eval-num 3` probe to inspect head and wrist RGB frames (`contact_sheet.jpg`, `ep*_timeline.jpg`, full-res PNGs).
2. Measure scene geometry directly from RGB: bread slice location/orientation, toaster body pose/yaw, top dark slot geometry in wrist RGB, and side lever position relative to toaster body.
3. Design perception and wrist visual servoing to be invariant across `make_toast` and `make_toast_random` (varying table textures, lighting, toaster pose/color, bread pose, and distractors): upright bread grasp/handoff -> wrist-guided alignment over slot -> smooth insertion -> single-finger lever press until latched.
4. Verify at `--eval-num 3` -> `10` -> full `25` on both configs and lock geometric edge cases in `test_w5_toast.py`.
```
