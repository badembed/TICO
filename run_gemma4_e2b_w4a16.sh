#!/usr/bin/env bash
# Run from a TICO checkout with the CUDA Python environment activated.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash run_gemma4_e2b_w4a16.sh [all|quantize|fp32|w4a16|eval] [--dry-run]
  all        Quantize, then evaluate W4A16 and FP32 (default)
  quantize   Write a new W4A16 checkpoint
  w4a16      Evaluate an existing W4A16 checkpoint
  fp32       Evaluate the original model
  eval       Evaluate both models without quantizing again

OUT defaults to ./out/gemma4_e2b_w4a16. MODEL can be a Hugging Face ID or a local
snapshot. TASKS defaults to ppl,hellaswag,vqa,mmmu,mmlu. Use TASKS=full for
these five tasks plus COCO, Video-MME and LLaVA-Bench.
EOF
}
fail() { echo "$*" >&2; exit 1; }

mode=${1:-all}
case "$mode" in
    -h|--help) usage; exit 0 ;;
    all|quantize|w4a16|fp32|eval) ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 2 && ( $# -lt 2 || "$2" == --dry-run ) ]] || fail "Expected [--dry-run]"
dry=${2:-}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
configs="$root/tico/quantization/examples/configs"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
py=${PYTHON:-python}
out=${OUT:-"$root/out/gemma4_e2b_w4a16"}
[[ "$out" == /* ]] || out="$PWD/$out"
checkpoint="$out/quantize/quantized_model.pt"
model=${MODEL:-google/gemma-4-E2B-it}
if [[ "$model" != /* && -d "$model" ]]; then model=$(cd "$model" && pwd); fi
cd "$root"
device=${DEVICE:-cuda:0}
standard=ppl,hellaswag,vqa,mmmu,mmlu
selection=${TASKS:-$standard}
if [[ "$selection" == full ]]; then selection="$standard,coco,videomme,llava_bench"; fi
[[ "$selection" != *, && "$selection" != *,,* ]] || fail "Empty task name"
IFS=, read -r -a tasks <<<"$selection"
for task in "${tasks[@]}"; do
    case "$task" in
        ppl|hellaswag|vqa|mmmu|mmlu|coco|videomme|llava_bench) ;;
        *) fail "Unknown task $task. Use vqa for VQAv2." ;;
    esac
done

run_step() {
    local dir=$1
    shift
    local cmd=("$py" -u -m "tico.quantization.examples.$1")
    shift
    cmd+=(--model "$model" --device "$device" --output-dir "$dir" "$@")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ -n "$dry" ]]; then return; fi
    mkdir -p "$dir"
    "${cmd[@]}" 2>&1 | tee "$dir/scores.log"
    touch "$dir/success"
}

if [[ -z "$dry" ]]; then
    if [[ "$mode" == quantize || "$mode" == all ]]; then
        [[ ! -e "$out/quantize" ]] || fail "Quantize directory exists. Use a fresh OUT or eval."
    elif [[ "$mode" != fp32 ]]; then
        [[ -s "$checkpoint" && -f "$out/quantize/success" ]] || fail "No completed W4A16 checkpoint in $out"
    fi
    "$py" - "$device" "$mode" "$selection" "$model" "$out" <<'PY'
import sys
from pathlib import Path
import yaml
import torch, transformers, datasets, accelerate, torchvision
from tico.quantization.recipes.stages import get_stage

device, mode, tasks, model, out = sys.argv[1:]
if mode in ("eval", "w4a16"):
    cfg = Path(out) / "quantize" / "effective_quantize_config.yaml"
    previous = yaml.safe_load(cfg.read_text())["model"]["name_or_path"]
    if model != previous:
        raise SystemExit(f"Use the same MODEL as for quantization ({previous})")
get_stage("lm_head_gptq")
print("torch", torch.__version__, "transformers", transformers.__version__, "datasets", datasets.__version__)
if device.startswith("cuda"):
    free, total = torch.cuda.mem_get_info(device)
    print(torch.cuda.get_device_name(device), f"{free / 2**30:.1f} / {total / 2**30:.1f} GiB free")
if mode != "quantize" and {"hellaswag", "mmlu"}.intersection(tasks.split(",")):
    from lm_eval.models.huggingface import HFLM
if mode != "quantize" and "coco" in tasks.split(","):
    import pycocotools.coco, pycocoevalcap.cider.cider
if mode != "quantize" and "videomme" in tasks.split(","):
    import decord, lmms_eval
PY
fi
if [[ "$mode" == all || "$mode" == quantize ]]; then
    run_step "$out/quantize" quantize --config "$configs/gemma4_e2b_w4a16.yaml"
    if [[ "$mode" == quantize ]]; then exit 0; fi
fi

if [[ -z "$dry" ]]; then
    mkdir -p "$out"
    results=$(mktemp -d "$out/eval-$(date -u +%Y%m%d-%H%M%S)-XXXXXX")
else
    results="$out/eval-dry-run"
fi
for task in "${tasks[@]}"; do
    for variant in w4a16 fp32; do
        if [[ "$mode" != all && "$mode" != eval && "$mode" != "$variant" ]]; then continue; fi
        dir="$results/$variant/$task"
        options=(--config "$configs/gemma4_eval_suite.yaml" --tasks "$task" --set model.trust_remote_code=false)
        if [[ "$variant" == w4a16 ]]; then options+=(--checkpoint "$checkpoint"); fi
        case "$task" in
            vqa) options+=(--set "evaluation.vqav2.output_dir=$dir/predictions") ;;
            mmmu) options+=(--set "evaluation.mmmu.output_jsonl=$dir/predictions.jsonl") ;;
            llava_bench)
                options+=(--set "evaluation.llava_bench.candidate_label=$variant"
                          --set "evaluation.llava_bench.output.dir=$dir"
                          --set "evaluation.llava_bench.output.answers=$dir/answers.jsonl"
                          --set "evaluation.llava_bench.output.reviews=$dir/reviews.jsonl"
                          --set "evaluation.llava_bench.output.summary=$dir/summary.json")
                ;;
        esac
        run_step "$dir" evaluate "${options[@]}"
    done
done
echo "Evaluation directory: $results"
