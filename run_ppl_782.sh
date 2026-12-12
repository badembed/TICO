#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./run_ppl_782.sh --case NAME [--compare-ppl] [Python script options]

--compare-ppl  Evaluate FP32 and the quantized model in one run. Print only
               the relative Wikitext-2 test PPL change. Lower PPL is better.
               Overrides --skip_fp32_ppl. Full output goes to
               ppl-782/NAME-compare.log.

Cases:
  fp32
  joint-mse-256
  separate-mse-256
  spq-mse-128
  spq-mse-256
  spq-smse-128
  spq-mse-for-gptq-128
  spq-mse-for-gptq-256
  spq-smse-for-gptq-128

Example: ./run_ppl_782.sh --case joint-mse-256 --device cuda
Quick check: ./run_ppl_782.sh --case joint-mse-256 --num_blocks 2 --nsamples_for_qcalibration 16 --skip_fp32_ppl
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if [[ $# -lt 2 || $1 != --case ]]; then
  usage >&2
  exit 2
fi

case_name=$2
shift 2

compare_ppl=false
if [[ ${1:-} == --compare-ppl ]]; then
  compare_ppl=true
  shift
fi

mx_args=(
  --gptq_v2 --linear_weight_bits 4
  --linear_io_qdtype mxint8 --norm_io_qdtype mxint8 --softmax_io_qdtype mxint8
)
spinquant_args=("${mx_args[@]}" --llama_gptq --gptq_adaptive_percdamp)

case "$case_name" in
  fp32)
    case_args=(--no_GPTQ --no_PTQ --no_spinquant)
    ;;
  joint-mse-256)
    case_args=("${mx_args[@]}" --llama_gptq --no_spinquant
      --gptq_mse mse --nsamples_for_qcalibration 256)
    ;;
  separate-mse-256)
    case_args=("${mx_args[@]}" --no_spinquant
      --gptq_mse mse --nsamples_for_qcalibration 256)
    ;;
  spq-mse-128)
    case_args=("${spinquant_args[@]}" --gptq_mse mse --nsamples_for_qcalibration 128)
    ;;
  spq-mse-256)
    case_args=("${spinquant_args[@]}" --gptq_mse mse --nsamples_for_qcalibration 256)
    ;;
  spq-smse-128)
    case_args=("${spinquant_args[@]}" --gptq_mse smse --nsamples_for_qcalibration 128)
    ;;
  spq-mse-for-gptq-128)
    case_args=("${spinquant_args[@]}" --gptq_mse mse_for_gptq --nsamples_for_qcalibration 128)
    ;;
  spq-mse-for-gptq-256)
    case_args=("${spinquant_args[@]}" --gptq_mse mse_for_gptq --nsamples_for_qcalibration 256)
    ;;
  spq-smse-for-gptq-128)
    case_args=("${spinquant_args[@]}" --gptq_mse smse_for_gptq --nsamples_for_qcalibration 128)
    ;;
  *)
    printf 'Unknown case: %s\n' "$case_name" >&2
    usage >&2
    exit 2
    ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -x .venv/bin/python ]]; then
  printf 'Missing .venv/bin/python. Set up the virtual environment in %s.\n' "$PWD" >&2
  exit 1
fi

mkdir -p ppl-782
command=(
  .venv/bin/python -u tico/quantization/wrapq/examples/quantize_full_qmodel_with_gptq.py
  --model HuggingFaceTB/SmolLM2-135M-Instruct
  --device cpu --dtype float32 --seed 42
  --calibration_dataset_mix wikitext --calibrate_seq_len 2048 --max_seq_len 2048
  "${case_args[@]}"
)

if [[ $compare_ppl == false ]]; then
  "${command[@]}" "$@" 2>&1 | tee "ppl-782/$case_name.log"
  exit
fi

for arg in "$@"; do
  if [[ $arg != --skip_fp32_ppl ]]; then
    command+=("$arg")
  fi
done

log_path="ppl-782/$case_name-compare.log"
if "${command[@]}" >"$log_path" 2>&1; then
  :
else
  run_status=$?
  printf 'Run failed with exit code %s. See %s/%s\n' "$run_status" "$PWD" "$log_path" >&2
  exit "$run_status"
fi

if ! awk '
  /Wikitext-2 test perplexity/ {
    if (getline != 1) next
    split($0, fields, ":")
    value = fields[2]
    gsub(/[[:space:]]/, "", value)
    if (value !~ /^[0-9]+([.][0-9]+)?$/) next
    if (fields[1] ~ /FP32/) fp32 = value
    if (fields[1] ~ /int16/) quantized = value
  }
  END {
    if (fp32 + 0 <= 0 || quantized + 0 <= 0) exit 1
    change = (fp32 - quantized) / fp32 * 100
    if (change > 0) printf "PPL improvement: %.2f%%\n", change
    else if (change < 0) printf "PPL regression: %.2f%%\n", -change
    else print "PPL change: 0.00%"
  }
' "$log_path"; then
  printf 'Could not read both Wikitext-2 test PPL values. See %s/%s\n' "$PWD" "$log_path" >&2
  exit 1
fi
