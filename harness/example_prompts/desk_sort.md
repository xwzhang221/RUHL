# Example Worker Prompt: Multi-Task Generalization Cliff (`desk_sort.py`)

Sanitized example of an actual worker prompt used to lift all three Long-Horizon tasks in `desk_sort.py` (`classify_objects` 53.9% -> 92.0%, `make_kong` 72.0% -> 96.0%, `organize_table` 59.5% -> 82.0% on full 50-ep official evaluation).

```text
You are a RUHL Live-Sim Policy Engineer owning `desk_sort.py`. Follow `harness/explore_policy_skill.md` and `harness/hardware_and_rules.md`.

TARGET (3-TASK LONG-HORIZON CLIFF IN ONE MODULE):
Full 50-ep Seed-0 evaluation revealed a sharp 10-ep -> 50-ep drop across all three `desk_sort.py` tasks:
1. `classify_objects`: 10-ep was 94.0%, full 50-ep dropped to 53.9% -> push to >= 88-96% on full `--eval-num 50`.
2. `organize_table`: 10-ep was 87.5%, full 50-ep dropped to 59.5% -> push to >= 85-95% on full `--eval-num 50`.
3. `make_kong`: 10-ep was 100.0%, full 50-ep dropped to 72.0% -> push to >= 94-100% on full `--eval-num 50`.

HARD ZERO-REGRESSION GATE:
Never regress any of the 3 tasks below its 50-ep baseline (`53.9%`, `59.5%`, `72.0%`).

LIVE-SIM CLOSED-LOOP PROTOCOL:
Run one foreground probe at a time on your dedicated GPU `<GPU_ID>`:
  python harness/live_probe.py \
    --gpu <GPU_ID> \
    --task <classify_objects|organize_table|make_kong> \
    --eval-num <10_or_50> \
    --out-dir probe_out

STRICT COMPLIANCE RULES:
1. FILE OWNERSHIP: Only edit `XPolicyLab/policy/RUHL/desk_sort.py` and `XPolicyLab/policy/RUHL/test_w5_desk_sort.py`. Never touch `deploy.py`, `vision.py`, `skills.py`, or any other module.
2. ZERO PRIVILEGED INFORMATION: Only use public head/wrist RGB frames, camera calibration, proprioceptive state, instruction text, `policy.log`, and official scores in `probe_out/`. Never inspect simulator `env/` or `task/` code.
3. ZERO NEURAL NETS AT INFERENCE: Pure Python + NumPy + OpenCV + SciPy only.
4. BEFORE COMMITTING: Remove all `probe_*` directories, pass `bash harness/gate_check.sh desk_sort.py`, and record exact verified 50-ep scores for all three tasks.

STRATEGY:
1. Since episodes 0-9 already score high, run `--eval-num 50` directly so you observe unseen ep 10-49 failure frames immediately.
2. Inspect `summary.txt`, `contact_sheet.jpg`, `ep*_timeline.jpg`, and full-res head/wrist RGB frames across failing ep 10-49 cases:
   - `classify_objects`: isolate unseen color/shape/lighting distributions, bin assignment errors, adjacent occlusion, grasp-miss recovery, and instruction category parsing.
   - `organize_table`: inspect which 1-2 items miss zones or knock neighbors (thin/low-contrast objects, table-edge reachability, arm-side selection, post-place verification).
   - `make_kong`: diagnose tile color/symbol confusion, occlusion, grasp rotation/slip, and row alignment collisions.
3. Fix each general geometric/visual-servoing root cause cleanly, add deterministic offline unit tests in `test_w5_desk_sort.py`, and verify all three tasks at full `--eval-num 50`.
```
