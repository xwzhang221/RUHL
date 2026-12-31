#!/usr/bin/env bash
# Portable RoboDojo + RUHL launch template for harness/live_probe.py.
#
# Signature expected by harness/live_probe.py:
#   launch_template.sh <gpu> <port> <tag> <task> <seed> <eval_num> <nenv>
#
# Customize via environment variables before running live_probe.py:
#   POLICY_NAME      Policy directory / RoboDojo policy name (default: RUHL)
#   POLICY_PYTHON    Python executable with numpy/opencv/scipy + XPolicyLab ws deps (default: python)
#   SIM_PYTHON       Python executable for RoboDojo / Isaac Sim (default: python)
#   CONDA_SH         Optional path to conda.sh (if activating a conda env)
#   CONDA_ENV        Optional conda env name for Isaac Sim / RoboDojo
#   RUHL_CACHE_ROOT  Per-GPU cache root (default: ${TMPDIR:-/tmp}/ruhl_cache)

set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${CONDA_SH:-}" ] && [ -n "${CONDA_ENV:-}" ]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
fi

gpu="$1"
port="$2"
tag="$3"
task="$4"
seed="$5"
eval_num="$6"
nenv="$7"

policy_name="${POLICY_NAME:-RUHL}"
policy_python="${POLICY_PYTHON:-python}"
sim_python="${SIM_PYTHON:-python}"
cache_root="${RUHL_CACHE_ROOT:-${TMPDIR:-/tmp}/ruhl_cache}"
cache="${cache_root}/g${gpu}"

mkdir -p "$cache/tmp" "$cache/home/.cache" "$cache/kit/cache" "logs/$tag"

export CUDA_VISIBLE_DEVICES="$gpu"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export NO_PROXY="localhost,127.0.0.1"
export no_proxy="localhost,127.0.0.1"
export TMPDIR="$cache/tmp"
export CUDA_CACHE_PATH="$cache/cuda"
export OPTIX_CACHE_PATH="$cache/optix"
export ROBODOJO_RUN_ID="$tag"
export EVAL_NUM="$eval_num"
export RECORD_DIR="$PWD/logs/$tag"

# Assemble PYTHONPATH for standard RoboDojo layout if IsaacLab/curobo exist.
isaac_paths=""
if [ -d "$PWD/third_party/IsaacLab/source" ]; then
  isaac_paths="$(find "$PWD/third_party/IsaacLab/source" -mindepth 1 -maxdepth 1 -type d -printf "%p:")"
fi
export PYTHONPATH="$PWD:$PWD/sim-deps:$PWD/XPolicyLab:${isaac_paths}$PWD/third_party/curobo:${PYTHONPATH:-}"

"$policy_python" -u XPolicyLab/serve.py \
  --config_path "XPolicyLab/policy/${policy_name}/deploy.yml" \
  --host 127.0.0.1 \
  --port "$port" \
  >"logs/$tag/policy.log" 2>&1 &
policy_pid=$!

cleanup() {
  kill "$policy_pid" 2>/dev/null || true
}
trap cleanup EXIT

sleep 2
kill -0 "$policy_pid"

"$sim_python" -u run_sim.py \
  --task_name "$task" \
  --env_cfg_type arx_x5 \
  --num_envs "$nenv" \
  --enable_cameras \
  --kit_args " --portable-root $cache/kit --/app/tokens/cache=$cache/kit/cache --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera" \
  --device_id "$gpu" \
  --policy_name "$policy_name" \
  --port "$port" \
  --protocol ws \
  --policy_server_url "ws://127.0.0.1:$port" \
  --additional_info "ckpt_name=no-checkpoint,action_type=joint" \
  --seed "$seed" \
  --host 127.0.0.1 \
  --headless \
  >"logs/$tag/sim.log" 2>&1
