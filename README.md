# RUHL: Robot-Use Heuristic Learning

**Pure-Python dual-arm manipulation policies on RoboDojo with no neural nets at inference time.**

[Project Blog](https://xwzhang221.github.io/RUHL/) · [Reproducible Workflow](docs/workflow.md) · [Architecture](docs/architecture.md) · [Prompts & Harness](harness/README.md)

Inspired by [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/), **RUHL** uses an offline coding agent to iteratively write, diagnose, unit-test, and refine classical visual-geometric control code from public camera observations alone. Unlike classic Code-as-Policies pipelines that orchestrate pretrained vision APIs (e.g., SAM, VLM detectors), depth sensors, or runtime LLMs, RUHL writes the entire perception-to-IK stack from scratch in pure Python (`NumPy`, `OpenCV`, `SciPy`), running on CPU in under **1 ms per step**.

![RUHL Overview](assets/ruhl_overview.png)

## Live Pure-RGB Rollouts (0 Neural Nets at Inference)

| Precision | Memory | Long-Horizon | Generalization |
| :---: | :---: | :---: | :---: |
| [![plug_in_charger 98.0%](assets/demos/plug_in_charger.webp)](assets/demos/plug_in_charger.webp)<br>`plug_in_charger` (`98.0%`) | [![press_by_number 96.0%](assets/demos/press_by_number.webp)](assets/demos/press_by_number.webp)<br>`press_by_number` (`96.0%`) | [![make_kong 96.0%](assets/demos/make_kong.webp)](assets/demos/make_kong.webp)<br>`make_kong` (`96.0%`) | [![arrange_largest_random 100%](assets/demos/arrange_largest_random.webp)](assets/demos/arrange_largest_random.webp)<br>`arrange_largest_rand` (`100%`) |
| [![insert_key 96.3%](assets/demos/insert_key.webp)](assets/demos/insert_key.webp)<br>`insert_key` (`96.3%`) | [![match_conveyor 98.0%](assets/demos/match_conveyor.webp)](assets/demos/match_conveyor.webp)<br>`match_conveyor` (`98.0%`) | [![play_stacking_toy 95.2%](assets/demos/play_stacking_toy.webp)](assets/demos/play_stacking_toy.webp)<br>`play_stacking_toy` (`95.2%`) | [![push_T_random 92.0%](assets/demos/push_T_random.webp)](assets/demos/push_T_random.webp)<br>`push_T_random` (`92.0%`) |

## Strict Setting (At Inference Time)

- **No neural nets at inference** (no VLA, VLM, SAM, DINO, or pretrained models)
- **No simulator ground-truth privileged state** (during both development and evaluation)
- **No 3D object meshes**
- **No human demonstrations or gradient training**
- **No runtime LLM tokens** (`<1 ms/step` on CPU)

All inputs pass through the locked whitelist in [`XPolicyLab/policy/RUHL/deploy.py`](XPolicyLab/policy/RUHL/deploy.py) (`SHA-256: a2021a3b5859674c...`): head and dual-wrist RGB streams, camera intrinsics/extrinsics, dual-arm proprioceptive state, and natural-language task instructions.

## Verified Official Results

Built with a single 20x weekly coding-agent quota, our released pure-Python policy reaches **90.66%** overall (`85.19%` success rate) across all **46/46** completed official Seed-0 **RoboDojo Agent Track** evaluations (1,700 total episodes: 50 episodes per task for Memory, Precision, and Long-Horizon; 25 base + 25 random per pair for Generalization), with 29/46 configs scoring ≥ 90% and 38/46 ≥ 80%. With more iteration, the ceiling can go even higher.

| Benchmark | Inference | Memory | Precision | Long-Horizon | Generalization | Overall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RoboDojo Agent Track** | Pure Python (0 NN) | `97.33%` | `94.91%` | `85.90%` | `84.49%` | **`90.66%`** |

![RUHL Pure-RGB Precision and Live Code](assets/ruhl_precision.png)

## Reproducible RUHL Workflow

RUHL evolves pure-Python policies through a **two-level closed-loop harness** that works with any coding agent (Claude Code, Codex, Antigravity, Cursor, etc.). Every script and prompt needed to reproduce the loop end to end is included in [`harness/`](harness/) and documented in [`docs/workflow.md`](docs/workflow.md):

![RUHL Reproducible Two-Level Closed-Loop Workflow](assets/ruhl_workflow.png)

1. **Contract Lock (`harness/audit_policy.py`)**: Enforces the `deploy.py` SHA-256 whitelist and blocks pretrained models, depth channels, and simulator-internal imports before every run.
2. **Wave Triage & Parallel Worktrees (`harness/summarize_eval.py`, `harness/spawn_worktree.sh`)**: Scores all tasks, groups failures by skill family, and spawns isolated `git worktree` workers with strict single-module ownership and one dedicated GPU each.
3. **Public-RGB Failure Exploration (`harness/live_probe.py`, `harness/explore_policy_skill.md`)**: Runs isolated probes returning **only** public head/wrist RGB contact sheets, 8-step 3-camera timelines, full-res keyframes, `policy.log`, and official scores; workers diagnose geometric/servoing root causes and add offline `pytest` regressions.
4. **Monotonic Gate & Merge (`harness/gate_check.sh`)**: Requires passing static audit + 353 offline unit tests + target score improvement + zero sibling regression before merging back to `main` for the next wave.

All prompts used in the loop are included directly in the repository:
- [`harness/coordinator_prompt_template.md`](harness/coordinator_prompt_template.md) (outer-loop wave orchestrator)
- [`harness/worker_prompt_template.md`](harness/worker_prompt_template.md) (inner-loop skill engineer)
- [`harness/explore_policy_skill.md`](harness/explore_policy_skill.md) (failure-driven exploration protocol)
- [`harness/hardware_and_rules.md`](harness/hardware_and_rules.md) (ARX X5 kinematic spec and strict non-hacking rules)
- [`harness/example_prompts/`](harness/example_prompts/) (sanitized example task prompts)

## Repository Layout

```text
RUHL/
├── XPolicyLab/policy/RUHL/          # 33 pure-Python runtime modules + 353 offline unit tests
│   ├── deploy.py / deploy.yml       # Locked official input whitelist (SHA-256 audited) & ws config
│   ├── policy.py / router.py        # Event-driven coroutine scheduler & instruction router
│   ├── arm.py / motion.py           # From-scratch 6-DoF ARX X5 FK, numerical IK & bimanual handoff
│   ├── eyes.py / vision.py          # Adaptive Lab background model & 3D geometric fitting
│   └── ...                          # 22 modular skill families (plug_key, digits, toast, desk_sort, etc.)
├── harness/                         # Turnkey reproducible offline RUHL closed-loop harness
│   ├── audit_policy.py              # Static anti-hacking & deploy.py SHA-256 verifier
│   ├── live_probe.py                # Isolated per-GPU Isaac Sim diagnostic probe (public RGB only)
│   ├── launch_template.sh           # Portable RoboDojo policy-server + simulator launcher
│   ├── spawn_worktree.sh            # One-command per-module git worktree & worker prompt generator
│   ├── gate_check.sh                # Local audit + 353 pytest + ruff + ownership verification gate
│   ├── summarize_eval.py            # Multi-task/seed _result.json aggregator & failure triage table
│   ├── coordinator_prompt_template.md
│   ├── worker_prompt_template.md
│   ├── explore_policy_skill.md
│   ├── hardware_and_rules.md
│   └── example_prompts/             # Sanitized example task prompts (desk_sort, toast)
├── docs/
│   ├── index.html                   # Project blog (GitHub Pages: xwzhang221.github.io/RUHL)
│   ├── workflow.md                  # Step-by-step end-to-end RUHL reproduction playbook
│   └── architecture.md              # 4-layer pure-code stack breakdown (L0 to L3)
└── assets/
```

## Quick Verification (No GPU Required)

Install lightweight runtime dependencies:

```bash
pip install -r requirements.txt
```

1. **Run the full local gate (audit + 353 offline unit tests + linter)** (verifies `deploy.py` SHA-256, zero forbidden imports, and all offline geometry/regression tests on CPU):

```bash
bash harness/gate_check.sh
```

Or run the compliance audit and test suite individually:

```bash
python harness/audit_policy.py --policy-dir XPolicyLab/policy/RUHL
python -m pytest -q XPolicyLab/policy/RUHL/
```

2. **Reproduce the live RoboDojo evaluation & RUHL closed-loop workflow**:

Copy or symlink `XPolicyLab/policy/RUHL` into your official [RoboDojo](https://robodojo-benchmark.com/) checkout and evaluate using `XPolicyLab/policy/RUHL/deploy.yml` (`deploy.py` / `model.py`). Follow [`docs/workflow.md`](docs/workflow.md) and [`harness/README.md`](harness/README.md) to run live probes, spawn parallel worktree workers, and reproduce the full wave-based evolution loop on your own GPUs.

## License

Released under the [MIT License](LICENSE).
