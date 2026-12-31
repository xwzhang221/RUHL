#!/usr/bin/env bash
# Spawn an isolated git worktree for a single RUHL skill module and print
# a ready-to-use prompt for any coding agent (Claude Code, Codex, Cursor, etc.).
#
# Usage:
#   bash harness/spawn_worktree.sh <module_name> <gpu_id> "<task_list>" [worktree_dir]
#
# Example:
#   bash harness/spawn_worktree.sh plug_key 0 "insert_key,plug_in_charger"

set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <module_name> <gpu_id> \"<task_list>\" [worktree_dir]" >&2
  exit 2
fi

module_name="${1%.py}"
module_file="${module_name}.py"
gpu_id="$2"
task_list="$3"
repo_root="$(git rev-parse --show-toplevel)"
wt_dir="${4:-$(dirname "$repo_root")/ruhl-wt-${module_name}}"
branch_name="ruhl/${module_name}"

if [ -d "$wt_dir" ]; then
  echo "Worktree already exists: $wt_dir"
else
  if git show-ref --verify --quiet "refs/heads/${branch_name}"; then
    git worktree add "$wt_dir" "$branch_name"
  else
    git worktree add -b "$branch_name" "$wt_dir" HEAD
  fi
fi

echo ""
echo "=== RUHL WORKER READY ==="
echo "Worktree : $wt_dir"
echo "Branch   : $branch_name"
echo "Module   : XPolicyLab/policy/RUHL/${module_file}"
echo "GPU      : $gpu_id"
echo "Tasks    : $task_list"
echo ""
echo "=== COPY-PASTE PROMPT FOR YOUR CODING AGENT ==="
sed \
  -e "s|<MODULE_FILE>|${module_file}|g" \
  -e "s|<MODULE_NAME>|${module_name}|g" \
  -e "s|<GPU_ID>|${gpu_id}|g" \
  -e "s|<TASK_LIST>|${task_list}|g" \
  "$repo_root/harness/worker_prompt_template.md"
