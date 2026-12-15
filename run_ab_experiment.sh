#!/usr/bin/env bash
# ==============================================================================
# Pan Lightweight NMT — 三路解码器 A/B/C 淘汰赛一键编排脚本
#
# 支持两种运行模式：
#   1. --smoke  : 本地 2 核 CPU 极速冒烟模式
#                 prepare_corpus.py --dry_run
#                 -> distill_pipeline.py --dry_run
#                 -> train.py --mode smoke (ssru / ctc / ctc_refine)
#                 -> eval.py --dry_run --int8 (三路汇总对比)
#   2. 默认正式模式 : Colab T4/L4 同数据对比实验（固定 10L Enc, d=256, d_ff=512）
#                 通过环境变量 DATA_TSV / SPM_MODEL / VAL_TSV / OUT_DIR 配置，
#                 依次完成 ssru / ctc / ctc_refine 的基础训练 + QAT 微调 + eval.py 统一评测。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="formal"

usage() {
  cat <<'EOF'
Usage:
  ./run_ab_experiment.sh [--smoke] [-h|--help]

Modes:
  --smoke       本地 CPU 极速冒烟：依次跑通 prepare_corpus.py --dry_run、
                distill_pipeline.py --dry_run、train.py --mode smoke (ssru/ctc/ctc_refine)
                与 eval.py --dry_run --int8 三路汇总对比。
  (default)     正式三路 A/B/C 淘汰赛：固定 10L Enc (d=256, d_ff=512)，在同份语料上
                依次运行 ssru、ctc、ctc_refine 基础训练 + QAT 微调 + eval.py 统一评测。

Environment Variables (正式模式):
  DATA_TSV      [必需] 蒸馏/平行训练语料 TSV/JSONL 路径
  SPM_MODEL     [可选] 16k SentencePiece .model 路径（缺省回退 ByteLevelTokenizer）
  VAL_TSV       [可选] 验证/评测 TSV 路径（传给 train.py --valid_data 与 eval.py --input_tsv；
                若留空则 eval.py 自动使用 --flores200）
  OUT_DIR       [可选] 实验产物根目录（默认 ./work/ab_experiment）

Optional Tuning Overrides (正式模式):
  EPOCHS        基础训练轮数（默认 10）
  QAT_EPOCHS    QAT 微调追加轮数（默认 2）
  BATCH_SIZE    微批大小（默认 128）
  GRAD_ACCUM    梯度累积步数（默认 2）
  LR            基础训练学习率（默认 3e-3）
  QAT_LR        QAT 微调学习率（默认 5e-4）
  SAVE_EVERY    周期保存步数（默认 500）
  SEED          随机种子（默认 42）
  DECODERS      空格分隔的解码器列表（默认 "ssru ctc ctc_refine"）
  PYTHON_BIN    Python 解释器路径（默认 python3）

Examples:
  # 1. 本地 CPU 极速冒烟
  ./run_ab_experiment.sh --smoke

  # 2. Colab T4/L4 正式三路淘汰赛
  DATA_TSV=/content/drive/MyDrive/pan/distilled_en_zh.tsv \
  SPM_MODEL=/content/drive/MyDrive/pan/spm_16k.model \
  VAL_TSV=/content/drive/MyDrive/pan/valid_en_zh.tsv \
  OUT_DIR=/content/drive/MyDrive/pan/ab_exp_v1 \
  ./run_ab_experiment.sh
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      MODE="smoke"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

log_stage() {
  echo ""
  echo "========================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "========================================================================"
}

log_info() {
  echo "[$(date '+%H:%M:%S')] $*"
}

require_script() {
  local script_name="$1"
  if [[ ! -f "${SCRIPT_DIR}/${script_name}" ]]; then
    echo "[ERROR] Required script not found: ${SCRIPT_DIR}/${script_name}" >&2
    exit 1
  fi
}

print_eval_summary() {
  local eval_dir="$1"
  shift
  "${PYTHON_BIN}" - "${eval_dir}" "$@" <<'PY'
import json
import sys
from pathlib import Path

eval_dir = Path(sys.argv[1])
decoders = sys.argv[2:]

print("\n| Decoder | Params (M) | Est. INT8 (MB) | BLEU | chrF++ | Avg Latency (ms) | Throughput (tok/s) |")
print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for dec in decoders:
    report_path = eval_dir / f"{dec}_int8.json"
    if not report_path.is_file():
        print(f"| {dec} | - | - | - | - | - | - |")
        continue
    data = json.loads(report_path.read_text(encoding="utf-8"))
    model_info = data.get("model", data)
    quality = data.get("quality", data)
    latency = data.get("latency", data)

    params_m = model_info.get("unique_params_m")
    if params_m is None and "unique_params" in model_info:
        params_m = float(model_info["unique_params"]) / 1e6
    int8_mb = model_info.get("est_int8_mb", model_info.get("int8_mb"))
    bleu = quality.get("bleu")
    chrf = quality.get("chrf_pp", quality.get("chrf2", quality.get("chrf")))
    avg_ms = latency.get("mean_total_ms", latency.get("avg_total_ms", latency.get("p50_ms")))
    tok_s = latency.get("throughput_tok_s", latency.get("tok_per_sec"))

    def fmt(val, spec=".2f"):
        return f"{val:{spec}}" if isinstance(val, (int, float)) else "-"

    print(
        f"| {dec} | {fmt(params_m)} | {fmt(int8_mb)} | {fmt(bleu)} | "
        f"{fmt(chrf)} | {fmt(avg_ms)} | {fmt(tok_s, '.1f')} |"
    )
PY
}

run_smoke_mode() {
  local smoke_dir="${OUT_DIR:-/tmp/pan_ab_smoke}"
  mkdir -p "${smoke_dir}/corpus" "${smoke_dir}/distill" "${smoke_dir}/ckpts" "${smoke_dir}/eval"

  log_stage "PAN A/B/C SMOKE MODE | OUT_DIR=${smoke_dir}"
  log_info "Python: $("${PYTHON_BIN}" --version 2>&1)"

  # Stage 1: prepare_corpus.py --dry_run
  require_script "prepare_corpus.py"
  log_stage "[Stage 1/4] 语料准备冒烟 (prepare_corpus.py --dry_run)"
  "${PYTHON_BIN}" prepare_corpus.py \
    --dry_run \
    --output "${smoke_dir}/corpus/prepared.tsv"

  # Stage 2: distill_pipeline.py --dry_run
  require_script "distill_pipeline.py"
  log_stage "[Stage 2/4] 多句 Batch 蒸馏与 MBR 重排冒烟 (distill_pipeline.py --dry_run)"
  "${PYTHON_BIN}" distill_pipeline.py \
    --dry_run \
    --batch_sentences 4 \
    --output_tsv "${smoke_dir}/distill/distilled.tsv" \
    --output_jsonl "${smoke_dir}/distill/distilled.jsonl"

  # Stage 3: train.py --mode smoke (ssru / ctc / ctc_refine)
  require_script "train.py"
  local decoders=(ssru ctc ctc_refine)
  for dec in "${decoders[@]}"; do
    log_stage "[Stage 3/4] 训练冒烟: decoder=${dec} (6L Enc, d=128, QAT + EMA)"
    "${PYTHON_BIN}" train.py \
      --mode smoke \
      --decoder "${dec}" \
      --d_model 128 \
      --n_heads 4 \
      --d_ff 256 \
      --enc_layers 6 \
      --dec_layers 1 \
      --smoke_samples 256 \
      --batch_size 32 \
      --epochs 2 \
      --max_steps 16 \
      --qat \
      --ema \
      --log_every 8 \
      --save_dir "${smoke_dir}/ckpts/${dec}"
  done

  # Stage 4: eval.py --dry_run --int8 (三路统一评测汇总)
  require_script "eval.py"
  log_stage "[Stage 4/4] 三路解码器 INT8 统一评测汇总 (eval.py --dry_run --int8)"
  for dec in "${decoders[@]}"; do
    log_info "Evaluating decoder=${dec} (dry_run + INT8)..."
    "${PYTHON_BIN}" eval.py \
      --dry_run \
      --int8 \
      --decoder "${dec}" \
      --d_model 128 \
      --n_heads 4 \
      --d_ff 256 \
      --enc_layers 6 \
      --dec_layers 1 \
      --report_json "${smoke_dir}/eval/${dec}_int8.json"
  done

  print_eval_summary "${smoke_dir}/eval" "${decoders[@]}"
  log_stage "SMOKE MODE COMPLETED SUCCESSFULLY | Artifacts: ${smoke_dir}"
}

run_formal_mode() {
  local data_tsv="${DATA_TSV:-}"
  local spm_model="${SPM_MODEL:-}"
  local val_tsv="${VAL_TSV:-}"
  local out_dir="${OUT_DIR:-${SCRIPT_DIR}/work/ab_experiment}"

  local epochs="${EPOCHS:-10}"
  local qat_epochs="${QAT_EPOCHS:-2}"
  local total_qat_epochs=$((epochs + qat_epochs))
  local batch_size="${BATCH_SIZE:-128}"
  local grad_accum="${GRAD_ACCUM:-2}"
  local lr="${LR:-3e-3}"
  local qat_lr="${QAT_LR:-5e-4}"
  local save_every="${SAVE_EVERY:-500}"
  local seed="${SEED:-42}"
  local decoders_str="${DECODERS:-ssru ctc ctc_refine}"

  if [[ -z "${data_tsv}" ]]; then
    echo "[ERROR] DATA_TSV environment variable is required in formal mode." >&2
    echo "        Run './run_ab_experiment.sh --help' for usage." >&2
    exit 1
  fi
  if [[ ! -f "${data_tsv}" ]]; then
    echo "[ERROR] DATA_TSV file not found: ${data_tsv}" >&2
    exit 1
  fi
  if [[ -n "${spm_model}" && ! -f "${spm_model}" ]]; then
    echo "[ERROR] SPM_MODEL file not found: ${spm_model}" >&2
    exit 1
  fi
  if [[ -n "${val_tsv}" && ! -f "${val_tsv}" ]]; then
    echo "[ERROR] VAL_TSV file not found: ${val_tsv}" >&2
    exit 1
  fi

  require_script "train.py"
  require_script "eval.py"

  mkdir -p "${out_dir}/ckpts" "${out_dir}/eval"

  log_stage "PAN A/B/C FORMAL TOURNAMENT (10L Enc, d=256, d_ff=512)"
  log_info "DATA_TSV   : ${data_tsv}"
  log_info "SPM_MODEL  : ${spm_model:-<none: ByteLevelTokenizer fallback>}"
  log_info "VAL_TSV    : ${val_tsv:-<none: eval.py will use --flores200>}"
  log_info "OUT_DIR    : ${out_dir}"
  log_info "DECODERS   : ${decoders_str}"
  log_info "SCHEDULE   : base_epochs=${epochs} (lr=${lr}) -> qat_epochs=+${qat_epochs} (lr=${qat_lr})"
  log_info "BATCH      : batch_size=${batch_size}, grad_accum=${grad_accum}, seed=${seed}"

  local common_data_args=( --train_data "${data_tsv}" )
  if [[ -n "${spm_model}" ]]; then
    common_data_args+=( --spm_model "${spm_model}" )
  fi
  if [[ -n "${val_tsv}" ]]; then
    common_data_args+=( --valid_data "${val_tsv}" )
  fi

  # Fixed 10L Deep & Thin Encoder architecture across all 3 candidates
  local arch_args=(
    --enc_layers 10
    --dec_layers 1
    --d_model 256
    --n_heads 8
    --d_ff 512
  )

  local qat_checkpoints=()
  read -r -a decoders <<< "${decoders_str}"

  for dec in "${decoders[@]}"; do
    local base_dir="${out_dir}/ckpts/${dec}_base"
    local qat_dir="${out_dir}/ckpts/${dec}_qat"
    mkdir -p "${base_dir}" "${qat_dir}"

    # Phase A: Full-precision / AMP base training
    log_stage "[Decoder: ${dec}] Phase A — 基础训练 (10L Enc, d=256, d_ff=512, epochs=${epochs})"
    "${PYTHON_BIN}" train.py \
      --mode train \
      "${common_data_args[@]}" \
      --decoder "${dec}" \
      "${arch_args[@]}" \
      --batch_size "${batch_size}" \
      --grad_accum "${grad_accum}" \
      --epochs "${epochs}" \
      --lr "${lr}" \
      --ema \
      --save_dir "${base_dir}" \
      --save_every "${save_every}" \
      --seed "${seed}"

    local base_ckpt="${base_dir}/best.pt"
    if [[ ! -f "${base_ckpt}" ]]; then
      base_ckpt="${base_dir}/latest.pt"
    fi
    if [[ ! -f "${base_ckpt}" ]]; then
      echo "[ERROR] Expected checkpoint not found under ${base_dir}" >&2
      exit 1
    fi

    # Phase B: Per-Channel INT8 QAT fine-tuning
    log_stage "[Decoder: ${dec}] Phase B — Per-Channel INT8 QAT 微调 (resume=${base_ckpt}, +${qat_epochs} epochs)"
    "${PYTHON_BIN}" train.py \
      --mode train \
      "${common_data_args[@]}" \
      --decoder "${dec}" \
      "${arch_args[@]}" \
      --batch_size "${batch_size}" \
      --grad_accum "${grad_accum}" \
      --epochs "${total_qat_epochs}" \
      --lr "${qat_lr}" \
      --ema \
      --qat \
      --resume "${base_ckpt}" \
      --save_dir "${qat_dir}" \
      --save_every "${save_every}" \
      --seed "${seed}"

    local qat_ckpt="${qat_dir}/best.pt"
    if [[ ! -f "${qat_ckpt}" ]]; then
      qat_ckpt="${qat_dir}/latest.pt"
    fi
    qat_checkpoints+=( "${qat_ckpt}" )
    log_info "[Decoder: ${dec}] QAT checkpoint ready: ${qat_ckpt}"
  done

  # Phase C: Unified evaluation across all 3 decoders
  log_stage "Phase C — 三路解码器统一 INT8 质量与延迟评测 (eval.py)"
  local eval_common_args=( --use_ema --int8 )
  if [[ -n "${spm_model}" ]]; then
    eval_common_args+=( --spm_model "${spm_model}" )
  fi
  if [[ -n "${val_tsv}" ]]; then
    eval_common_args+=( --input_tsv "${val_tsv}" )
  else
    eval_common_args+=( --flores200 )
  fi

  for idx in "${!decoders[@]}"; do
    local dec="${decoders[$idx]}"
    local ckpt="${qat_checkpoints[$idx]}"
    log_info "Evaluating ${dec}: ${ckpt}"
    "${PYTHON_BIN}" eval.py \
      --checkpoint "${ckpt}" \
      "${eval_common_args[@]}" \
      --report_json "${out_dir}/eval/${dec}_int8.json"
  done

  print_eval_summary "${out_dir}/eval" "${decoders[@]}"
  log_stage "FORMAL A/B/C TOURNAMENT COMPLETED | Artifacts: ${out_dir}"
}

if [[ "${MODE}" == "smoke" ]]; then
  run_smoke_mode
else
  run_formal_mode
fi
