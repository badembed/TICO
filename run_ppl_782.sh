#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./run_ppl_782.sh --case NAME [Python script options]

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
.venv/bin/python -u tico/quantization/wrapq/examples/quantize_full_qmodel_with_gptq.py \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --device cpu --dtype float32 --seed 42 \
  --calibration_dataset_mix wikitext --calibrate_seq_len 2048 --max_seq_len 2048 \
  "${case_args[@]}" "$@" 2>&1 | tee "ppl-782/$case_name.log"
