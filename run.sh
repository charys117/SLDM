#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: run.sh [--after-pid <pid>] <config_path> <cuda_device> [-- <extra run.py args>]

Options:
  --after-pid <pid>  Wait until <pid> exits before starting the job.
  -h, --help         Show this help.
EOF
}

after_pid=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --after-pid)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --after-pid" >&2
        usage
        exit 1
      fi
      if [[ -z "${2}" ]]; then
        echo "Missing value for --after-pid" >&2
        usage
        exit 1
      fi
      if [[ -n "$after_pid" ]]; then
        echo "--after-pid specified multiple times" >&2
        usage
        exit 1
      fi
      after_pid="$2"
      shift 2
      ;;
    --after-pid=*)
      if [[ -n "$after_pid" ]]; then
        echo "--after-pid specified multiple times" >&2
        usage
        exit 1
      fi
      after_pid="${1#*=}"
      if [[ -z "$after_pid" ]]; then
        echo "Missing value for --after-pid" >&2
        usage
        exit 1
      fi
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

config_path=$1
cuda_device=$2
shift 2
extra_args=("$@")

runpy_args=()
while [[ ${#extra_args[@]} -gt 0 ]]; do
  case "${extra_args[0]}" in
    --after-pid)
      if [[ ${#extra_args[@]} -lt 2 ]]; then
        echo "Missing value for --after-pid" >&2
        usage
        exit 1
      fi
      if [[ -z "${extra_args[1]}" ]]; then
        echo "Missing value for --after-pid" >&2
        usage
        exit 1
      fi
      if [[ -n "$after_pid" ]]; then
        echo "--after-pid specified multiple times" >&2
        usage
        exit 1
      fi
      after_pid="${extra_args[1]}"
      extra_args=("${extra_args[@]:2}")
      ;;
    --after-pid=*)
      if [[ -n "$after_pid" ]]; then
        echo "--after-pid specified multiple times" >&2
        usage
        exit 1
      fi
      after_pid="${extra_args[0]#*=}"
      if [[ -z "$after_pid" ]]; then
        echo "Missing value for --after-pid" >&2
        usage
        exit 1
      fi
      extra_args=("${extra_args[@]:1}")
      ;;
    --)
      extra_args=("${extra_args[@]:1}")
      runpy_args+=("${extra_args[@]}")
      extra_args=()
      ;;
    *)
      runpy_args+=("${extra_args[0]}")
      extra_args=("${extra_args[@]:1}")
      ;;
  esac
done
extra_args=("${runpy_args[@]}")

if [[ -n "$after_pid" && ! "$after_pid" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid --after-pid value (expected positive integer): $after_pid" >&2
  exit 1
fi

python_bin=".venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "Python interpreter not found at $python_bin" >&2
  exit 1
fi

log_dir="logs"
mkdir -p "$log_dir"
temp_config="${SLDM_RUN_SH_TEMP_CONFIG:-}"
log_file="${SLDM_RUN_SH_LOG_FILE:-}"

if [[ -z "$temp_config" ]]; then
  if [[ ! -f "$config_path" ]]; then
    echo "Config not found: $config_path" >&2
    exit 1
  fi

  temp_dir=$(mktemp -d "/tmp/tmpXXXXXXXX")
  random_name=$(basename "$temp_dir")
  random_name="${random_name#tmp}"
  temp_config="${temp_dir}/config.toml"
  cp "$config_path" "$temp_config"
else
  if [[ ! -f "$temp_config" ]]; then
    echo "Temp config not found: $temp_config" >&2
    exit 1
  fi
fi

if [[ -z "$log_file" ]]; then
  if [[ -z "${random_name:-}" ]]; then
    random_name=$(basename "$(dirname "$temp_config")")
    random_name="${random_name#tmp}"
  fi
  log_file="${log_dir}/${random_name}.log"
fi

: > "$log_file"

echo "Config copied to: $temp_config"
echo "Logging to: $log_file"
echo "CUDA_VISIBLE_DEVICES=$cuda_device"

if [[ -n "$after_pid" && -z "${SLDM_RUN_SH_INTERNAL:-}" ]]; then
  nohup env \
    SLDM_RUN_SH_INTERNAL=1 \
    SLDM_RUN_SH_TEMP_CONFIG="$temp_config" \
    SLDM_RUN_SH_LOG_FILE="$log_file" \
    "$0" \
    --after-pid "$after_pid" \
    "$config_path" \
    "$cuda_device" \
    -- \
    "${extra_args[@]}" \
    >"$log_file" 2>&1 < /dev/null &
  queued_pid=$!
  echo "Queued run.sh in background (pid $queued_pid)"
  exit 0
fi

if [[ -n "$after_pid" ]]; then
  if kill -0 "$after_pid" 2>/dev/null; then
    echo "Waiting for pid $after_pid to finish..."
    while kill -0 "$after_pid" 2>/dev/null; do
      sleep 5
    done
    echo "pid $after_pid finished; starting job."
  else
    echo "pid $after_pid is not running; starting job."
  fi
fi

PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="$cuda_device" nohup "$python_bin" run.py --config "$temp_config" "${extra_args[@]}" >>"$log_file" 2>&1 &
pid=$!
echo "Started run.py in background (pid $pid)"
