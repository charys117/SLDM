#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <config_path> <cuda_device> [-- <extra run.py args>]" >&2
  exit 1
fi

config_path=$1
cuda_device=$2
shift 2
extra_args=("$@")

if [[ ! -f "$config_path" ]]; then
  echo "Config not found: $config_path" >&2
  exit 1
fi

python_bin=".venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "Python interpreter not found at $python_bin" >&2
  exit 1
fi

temp_dir=$(mktemp -d "/tmp/tmpXXXXXXXX")
random_name=$(basename "$temp_dir")
random_name="${random_name#tmp}"
temp_config="${temp_dir}/config.toml"
cp "$config_path" "$temp_config"

log_dir="logs"
mkdir -p "$log_dir"
log_file="${log_dir}/${random_name}.log"

: > "$log_file"

echo "Config copied to: $temp_config"
echo "Logging to: $log_file"
echo "CUDA_VISIBLE_DEVICES=$cuda_device"

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="$cuda_device" nohup "$python_bin" run.py --config "$temp_config" "${extra_args[@]}" >"$log_file" 2>&1 &
pid=$!
echo "Started run.py in background (pid $pid)"
