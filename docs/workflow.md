# Reproducing the End-to-End RUHL Workflow

This guide documents the exact closed-loop multi-agent workflow used to evolve RUHL's pure-Python manipulation policies on **RoboDojo Agent Track** from public RGB observations alone. Any coding agent (Claude Code, Codex, Antigravity, Cursor, or a custom agent loop) can execute this workflow out of the box.

## Overview: Two-Level Closed-Loop Evolution

RUHL separates **orchestration** (wave-level evaluation, failure triage, and worktree isolation) from **skill synthesis** (single-module visual-geometric debugging and unit testing):

```mermaid
flowchart TD
    S0["Stage 0: Contract Lock (deploy.py SHA-256 + audit_policy.py)"]
    S1["Stage 1: Full Eval & Triage (summarize_eval.py)"]
    S2["Stage 2: Parallel Isolation (spawn_worktree.sh per module + dedicated GPU)"]
    S3["Stage 3: Public-RGB Probe & Root-Cause Edit (live_probe.py + explore_policy_skill.md)"]
    S4{"Stage 4: Monotonic Gate (gate_check.sh + sibling zero-regression)"}
    M["Merge to main & start next Wave"]
    R["Revert & test next hypothesis"]

    S0 --> S1 --> S2 --> S3 --> S4
    S4 -- Pass --> M --> S1
    S4 -- Fail / Regress --> R --> S3
```

---

## Prerequisites

1. **Clone RUHL and install lightweight CPU runtime dependencies**:
   ```bash
   git clone https://github.com/xwzhang221/RUHL.git
   cd RUHL
   pip install -r requirements.txt
   ```
   Verify that the static compliance audit and all 353 offline unit tests pass locally (no GPU needed):
   ```bash
   bash harness/gate_check.sh
   ```

2. **Prepare an official [RoboDojo](https://robodojo-benchmark.com/) environment** (Linux + Isaac Sim + GPU) and configure environment variables for the live probe harness:
   ```bash
   export ROBODOJO_ROOT=/path/to/RoboDojo
   export RUHL_LAUNCH_SH="$PWD/harness/launch_template.sh"
   export RUHL_LIVE_ROOT=/tmp/ruhl_live

   # Optional: point launch_template.sh to separate policy/sim Python environments
   export POLICY_NAME=RUHL
   export POLICY_PYTHON=/path/to/policy_venv/bin/python
   export SIM_PYTHON=/path/to/isaac_env/bin/python
   ```
   Ensure `XPolicyLab/policy/RUHL/deploy.yml` is present (included in this repo) so RoboDojo's `XPolicyLab/serve.py` loads `XPolicyLab.policy.RUHL.model:Model` over WebSocket.

---

## Stage 0: Lock the Zero-Privilege Contract

Every simulation launch is gated by [`harness/audit_policy.py`](../harness/audit_policy.py):

- Verifies [`XPolicyLab/policy/RUHL/deploy.py`](../XPolicyLab/policy/RUHL/deploy.py) matches the locked SHA-256 (`a2021a3b5859674c...`), which strips every simulator field except:
  - `cam_head`, `cam_left_wrist`, `cam_right_wrist` (`640x480x3` RGB + `3x3` intrinsics + `4x4` extrinsics)
  - Dual-arm proprioceptive state (`arm_joint_state`, `ee_pose`, `ee_joint_state`)
  - Natural-language `instruction` string
- Blocks any neural-network / pretrained-weight loader (`torch.load`, `transformers`, `ultralytics`, `segment_anything`, `groundingdino`, `onnxruntime`, `.pth`, `.safetensors`), depth channel, or simulator-internal import (`env`, `task`, `reward_manager`, `layout_id`).

Workers are strictly forbidden from modifying `deploy.py` or inspecting RoboDojo's `env/` or `task/` source code.

---

## Stage 1: Baseline Evaluation & Wave Failure Triage

Run official RoboDojo evaluation (or collect existing `_result.json` outputs) and generate a lowest-score-first failure triage table:

```bash
python harness/summarize_eval.py \
  --eval-root "$ROBODOJO_ROOT/eval_result/RoboDojo" \
  --policy-name RUHL \
  --out-md eval_progress.md \
  --out-csv eval_progress.csv
```

Group underperforming tasks by their owning skill module under `XPolicyLab/policy/RUHL/` (for example: `plug_key.py`, `precision_skills.py`, `digits.py`, `pouring.py`, `planar.py`, `packing.py`, `articulation.py`, `memory_skills.py`, `generalization.py`). Assign **disjoint modules** to parallel workers so merge conflicts never happen.

---

## Stage 2: Spawn Parallel Isolated Workers

For each targeted skill family, spin up an isolated `git worktree` bound to one dedicated GPU:

```bash
# Example: launch 3 parallel skill worktrees on GPUs 0, 1, 2
bash harness/spawn_worktree.sh plug_key         0 "insert_key,plug_in_charger"
bash harness/spawn_worktree.sh precision_skills 1 "play_Xylophone,insert_tubes"
bash harness/spawn_worktree.sh pouring          2 "pour_liquid_into_cup"
```

`spawn_worktree.sh` creates a clean worktree branch (`ruhl/<module>`) and prints a filled-in prompt from [`harness/worker_prompt_template.md`](../harness/worker_prompt_template.md). For the outer-loop orchestrator, use [`harness/coordinator_prompt_template.md`](../harness/coordinator_prompt_template.md), and see [`harness/example_prompts/`](../harness/example_prompts/) for sanitized example task prompts (`desk_sort.md`, `toast_from_scratch.md`). Launch your coding agent inside each worktree directory with that prompt, pointing it to:
- [`harness/explore_policy_skill.md`](../harness/explore_policy_skill.md) (failure-driven exploration methodology)
- [`harness/hardware_and_rules.md`](../harness/hardware_and_rules.md) (verified ARX X5 kinematic chain and compliance spec)

---

## Stage 3: Closed-Loop Public-RGB Diagnosis & Code Iteration

Inside its worktree, each worker repeats a tight empirical loop:

1. **Run an audited live probe** (escalating `--eval-num` from `3` -> `10` -> `25`/`50`):
   ```bash
   python harness/live_probe.py \
     --gpu 0 \
     --task insert_key \
     --eval-num 3 \
     --out-dir probe_out
   ```
   `live_probe.py` copies the worktree's policy into an isolated per-GPU runtime directory (`$RUHL_LIVE_ROOT/ruhl_live_g<gpu>`), enforces `audit_policy.py`, executes RoboDojo, and returns **only** public observations:
   - `probe_out/summary.txt`: official episode scores + truncated `policy.log`
   - `probe_out/contact_sheet.jpg`: 1 passing episode + up to 3 failing episodes (head + wrist snapshots)
   - `probe_out/ep<k>_timeline.jpg`: 8-timestamp x 3-camera timeline for the first failing episode
   - `probe_out/ep<k>_{head,lw,rw}_*.png`: full-resolution `640x480` RGB keyframes

2. **Diagnose physical root causes from public RGB**:
   Following [`explore_policy_skill.md`](../harness/explore_policy_skill.md), the agent contrasts passing vs. failing frames, asks *"which two physical situations did the code treat as identical?"*, measures millimeter or pixel alignment errors directly from RGB + camera calibration, and designs a falsifiable fix rather than blind threshold tuning.

3. **Edit owned module & add offline unit tests**:
   The agent updates only `XPolicyLab/policy/RUHL/<module>.py` (pure Python: `NumPy`, `OpenCV`, `SciPy`) and adds deterministic regression tests in `XPolicyLab/policy/RUHL/test_*.py` locking in the newly solved geometric edge case.

---

## Stage 4: Monotonic Regression Gate & Wave Merge

Before keeping any edit or merging a worker branch back to `main`, enforce all four gates:

1. **Local gate (CPU, <4 s)**:
   ```bash
   rm -rf probe_*
   bash harness/gate_check.sh plug_key.py
   ```
   This verifies clean working tree hygiene, `deploy.py` SHA-256 + zero forbidden imports, all 353 offline `pytest` tests, `ruff`, and strict single-module file ownership.
2. **Long-episode live validation**: Re-run `live_probe.py` with `--eval-num 25` or `50` on the target task.
3. **Sibling zero-regression check**: Run `live_probe.py` on every other task routed through the same module.
4. **Monotonic merge rule**: Keep and merge into `main` **only** if target score strictly improves with zero regression on sibling tasks; otherwise revert and test the next hypothesis.

After merging all winning workers from a wave into `main`, re-run full long-episode evaluation (`summarize_eval.py`) to refresh the overall 4-dimension score and launch the next wave.
