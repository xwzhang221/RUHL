---
name: explore-policy
description: "Use when iterating a program policy from task feedback. Find a shared failure, propose different ways to decide, and design a probe that could change the next experiment."
---

# Exploring Program Policies from Failure Feedback

Maintain two distinct records at all times:
1. **Per-input observation trace**: What did the program observe on a specific input, and what action/decision did it make?
2. **Batch failure synthesis**: What shared pattern emerged across a batch of failures, what edit does it justify, and what probe will validate it first?

## Core Principles

- **Contrast failures against nearby successes**: Start from reproducible shared failures, and pull similar inputs where the policy succeeded. Ask: *"Which two physical situations did the program treat as identical when they should be distinguished?"* Pinpoint the exact step where the distinguishing cue was dropped. Always separate observed facts, hypotheses, and currently undecidable cases.
- **Pause before blind parameter tuning**: Write down each candidate hypothesis's execution path and at least one concrete scenario where it disagrees with the current policy. After at most two rounds of tuning within the same algorithmic structure, stop and audit the shared implicit assumption behind all candidates. Propose an experiment capable of falsifying that assumption, and state beforehand how a negative result would change your next step.
- **Test discriminating inputs, not just averages**: When choosing among rules in the same family, find inputs where they predict different actions. When suspecting the whole family is missing a physical cue, find inputs where they all agree yet an alternative physical explanation predicts the opposite. Never generalize beyond the version actually tested. When intervening on inputs, verify whether the desired answer should stay invariant or change.
- **Run small, decision-changing controls first**: Save the raw prediction and a brief rationale before running each probe. Compare newly fixed, newly broken, and persistently failing episodes on the same seed set. Every keep, edit, merge, or discard decision must point to concrete evidence. Defer edits with unclear gain; open a clean alternative approach when a genuinely new failure mode appears.
- **Prune and distill after every new best score**: Once a new best score is reached, attempt to delete or simplify old ad-hoc rules and re-test all affected tasks. At the end of a cycle, extract one reusable, task-agnostic experiment-selection rule (trigger condition, reusable check, scope boundary) and treat it as a falsifiable hypothesis for future tasks.

## Decision Table: Next Minimal Discriminating Probe

| Trigger Condition | Next Minimal Discriminating Experiment |
| :--- | :--- |
| Five candidate proposals make almost identical decisions on similar inputs | Find one input where two rules should disagree, run both, and verify whether the signal difference was erased upstream before the decision. Record each rule's unique wins and losses. |
| Two consecutive rounds only re-order existing candidates | Count how many failures do not even have a valid candidate generated. Hold decision logic and compute budget fixed; test changing the observed signal or candidate generator instead. |
| Adding an observation cue loses score, and removing it also loses score | Keep everything else fixed and test placing that cue at a different pipeline stage. Separate gains from new information vs. losses from crowding out existing cues. |
| Combining two individually good fixes becomes unstable | Evaluate all four ablations (both, A only, B only, neither) on identical seeds and deployment settings. Measure how much unique recovery each fix actually contributes. |
| Small-probe conclusions reverse on full deployment | Change only the single condition most likely responsible for the reversal. Freeze further parameter tuning until the reversal cause is isolated. |
