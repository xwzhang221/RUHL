# RUHL Closed-Loop Harness

This directory contains the turnkey, reproducible offline Heuristic Learning harness used to evolve pure-Python dual-arm manipulation policies on RoboDojo Agent Track without neural network weights, depth sensors, or privileged simulator state.

See [`docs/workflow.md`](../docs/workflow.md) for the complete end-to-end reproduction playbook.

## Contents

| File | Purpose |
| :--- | :--- |
| [`audit_policy.py`](audit_policy.py) | Static anti-hacking auditor: verifies `deploy.py` SHA-256 lock, Python syntax, and zero pretrained-weight, depth, or simulator-internal imports. |
| [`live_probe.py`](live_probe.py) | Audited per-GPU Isaac Sim diagnostic probe. Isolates each worker's runtime directory and returns **only** public RGB frames (`contact_sheet.jpg`, `ep*_timeline.jpg`, 640x480 key frames), `policy.log`, and official episode scores. |
| [`launch_template.sh`](launch_template.sh) | Portable RoboDojo policy-server + headless simulator launch script matching `live_probe.py`'s CLI contract (parameterized via environment variables). |
| [`spawn_worktree.sh`](spawn_worktree.sh) | Creates an isolated `git worktree` branch for a skill module and prints a ready-to-paste coding-agent prompt with file-ownership rules filled in. |
| [`gate_check.sh`](gate_check.sh) | One-command local gate run before every probe and merge: temporary-dir hygiene, `audit_policy.py`, 353 offline `pytest` tests, `ruff`, and optional single-module ownership verification. |
| [`summarize_eval.py`](summarize_eval.py) | Aggregates official RoboDojo `_result.json` files across tasks/seeds, verifies layout uniqueness, and outputs a lowest-score-first failure triage table (Markdown + CSV). |
| [`explore_policy_skill.md`](explore_policy_skill.md) | Failure-driven heuristic exploration protocol followed by coding-agent workers. |
| [`hardware_and_rules.md`](hardware_and_rules.md) | Verified ARX X5 dual-arm kinematic specification and non-hacking rules. |
| [`coordinator_prompt_template.md`](coordinator_prompt_template.md) | Outer-loop wave coordinator prompt (triage, worktree dispatch, monotonic merge gates). |
| [`worker_prompt_template.md`](worker_prompt_template.md) | Inner-loop worker prompt template injected into each isolated skill worktree. |
| [`example_prompts/`](example_prompts/) | Sanitized example worker prompts (`desk_sort.md`, `toast_from_scratch.md`) used during live evolution. |

## Quick Local Check (No GPU Required)

```bash
bash harness/gate_check.sh
```

## Live Closed-Loop Probe (Requires Official RoboDojo + GPU)

```bash
export ROBODOJO_ROOT=/path/to/RoboDojo
export RUHL_LAUNCH_SH="$PWD/harness/launch_template.sh"
export RUHL_LIVE_ROOT=/tmp/ruhl_live

python harness/live_probe.py \
  --gpu 0 \
  --task insert_key \
  --eval-num 3 \
  --out-dir probe_out
```
