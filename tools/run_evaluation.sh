#!/usr/bin/env bash
set -euo pipefail

dataset="${1:-}"
device="${2:-cuda}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root/repository${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin="${PYTHON_BIN}"
elif command -v python >/dev/null 2>&1; then
  python_bin="$(command -v python)"
else
  python_bin="$(command -v python3)"
fi
output_root="${OUTPUT_ROOT:-$root/outputs}"

case "$dataset" in
  brats)
    config="$root/repository/configs/brats2021_train.yaml"
    checkpoint="$root/weights/best_weight/brats2021_epoch0066_checkpoint_snapshot_latest_model.pth"
    split=valid
    batch_size=11
    ;;
  chaos)
    config="$root/repository/configs/chaos_train.yaml"
    checkpoint="$root/weights/best_weight/chaos_latest_model_epoch0100.pth"
    split=valid
    batch_size=1
    ;;
  diff5t)
    config="$root/repository/configs/diff5t_train.yaml"
    checkpoint="$root/weights/best_weight/diff5t_epoch0095_inference_weights.pth"
    split=test
    batch_size=4
    ;;
  *)
    echo "usage: $0 {brats|chaos|diff5t} [device]" >&2
    exit 2
    ;;
esac

if [[ ! -f "$checkpoint" ]]; then
  echo "checkpoint not found: $checkpoint" >&2
  echo "Download weights from https://huggingface.co/wanghekai/priorfm-checkpoints/tree/main into weights/best_weight first." >&2
  exit 1
fi

mkdir -p "$output_root/$dataset"
exec "$python_bin" -m priorfm.scripts.evaluate_full_2d_metrics \
  --config_path "$config" \
  --checkpoint_path "$checkpoint" \
  --split "$split" \
  --output_dir "$output_root/$dataset" \
  --device "$device" \
  --batch_size "$batch_size" \
  --num_workers 4 \
  --num_steps 10 \
  --log_every 100
