#!/usr/bin/env python3
"""
Pan Lightweight NMT Evaluation & On-Device Latency Benchmark (`eval.py`)

Features:
  1. Model & Tokenizer Loading:
     - `--checkpoint <path.pt>`: Automatically restores `NMTConfig`, `DeepThinNMT`,
       `qat_enabled` state, optional EMA shadow weights (`--use_ema`), and `decoder_type`.
     - `--spm_model <path.model>`: Loads SentencePiece `.model`, or automatically falls
       back to `ByteLevelTokenizer` (vocab=260, zero external dependencies).
     - `--shortlist <path.json>`: Optional lexical shortlist JSON exported by
       `shortlist_and_quant.py` to accelerate `ssru` decoding.
     - `--int8`: CPU dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic`).
  2. Evaluation Datasets:
     - `--input_tsv <path>`: Two-column `src\\ttgt` TSV evaluation file.
     - `--flores200`: Loads FLORES-200 `devtest` via Hugging Face `datasets`
       (with `--src_lang` / `--tgt_lang`, e.g. `eng_Latn` -> `zho_Hans`).
     - `--dry_run`: Built-in 16 real EN-ZH evaluation pairs (+ in-memory smoke model
       when `--checkpoint` is omitted) for zero-dependency offline CPU verification.
  3. Quality Metrics & Latency Profiling:
     - Quality: Uses official `sacrebleu` for chrF++ & BLEU when installed; otherwise
       falls back to built-in zero-dependency chrF++ / BLEU-4 marked `[builtin]`.
       Optional `--comet` support when `unbabel-comet` is installed.
     - Latency: Batch=1 end-to-end P50 / P95 latency (ms), Encoder / Decoder mean
       breakdown (ms), and overall throughput (tok/s).
     - Outputs a clean Markdown summary table and optional `--report_json <path>`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Ensure sibling modules (`model.py`, `train.py`) are always importable
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from model import (  # noqa: E402
    DeepThinNMT,
    NMTConfig,
    QATLinear,
    VALID_DECODER_TYPES,
    estimate_model_size,
)


# ---------------------------------------------------------------------------
# 1. Built-in 16 Real EN-ZH Evaluation Pairs (`--dry_run`)
# ---------------------------------------------------------------------------

BUILTIN_EN_ZH_PAIRS: List[Tuple[str, str]] = [
    (
        "The new neural machine translation model runs locally on a laptop CPU without internet access.",
        "这款新型神经机器翻译模型无需联网即可在笔记本电脑的处理器上本地运行。",
    ),
    (
        "Please remember to save your work before closing the application.",
        "请在关闭应用程序前记得保存您的工作。",
    ),
    (
        "Heavy rain is expected across the coastal region tomorrow afternoon.",
        "预计明天下午沿海地区将迎来强降雨。",
    ),
    (
        "Quantization reduces memory footprint while keeping translation quality nearly unchanged.",
        "量化技术在几乎不损失翻译质量的前提下显著降低了内存占用。",
    ),
    (
        "Could you tell me where the nearest subway station is located?",
        "请问最近的地铁站在哪里？",
    ),
    (
        "Global renewable energy capacity grew at a record pace last year.",
        "去年全球可再生能源装机容量以创纪录的速度增长。",
    ),
    (
        "The meeting has been rescheduled to Thursday morning at ten o'clock.",
        "会议已改期至周四上午十点举行。",
    ),
    (
        "Researchers published an open-source dataset containing two hundred languages.",
        "研究人员发布了一个包含两百种语言的开源数据集。",
    ),
    (
        "Fresh vegetables and fruits are delivered to the market every morning.",
        "每天早上都有新鲜的蔬菜和水果运送到市场。",
    ),
    (
        "Low latency is essential for real-time speech and text translation on edge devices.",
        "低延迟对于端侧设备上的实时语音和文本翻译至关重要。",
    ),
    (
        "She finished reading the entire novel during her flight to Tokyo.",
        "她在飞往东京的航班上读完了整本小说。",
    ),
    (
        "Make sure the battery is fully charged before starting the firmware update.",
        "在开始固件更新之前，请确保电池电量已充满。",
    ),
    (
        "The museum will remain open until nine in the evening on weekends.",
        "该博物馆周末将开放至晚上九点。",
    ),
    (
        "Knowledge distillation transfers accuracy from a large teacher model to a compact student.",
        "知识蒸馏将大型教师模型的精度迁移到紧凑的学生模型中。",
    ),
    (
        "Thank you for your patience while we resolve this technical issue.",
        "感谢您在我们解决此技术问题期间的耐心等待。",
    ),
    (
        "Artificial intelligence tools are transforming how engineers write and test software.",
        "人工智能工具正在改变工程师编写和测试软件的方式。",
    ),
]


# ---------------------------------------------------------------------------
# 2. Tokenizers (SentencePiece with ByteLevelTokenizer Fallback)
# ---------------------------------------------------------------------------

class ByteLevelTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer matching `train.py` (vocab_size = 260)."""

    def __init__(self, pad_id: int = 0, bos_id: int = 1, eos_id: int = 2, unk_id: int = 3):
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.offset = 4
        self.vocab_size = 256 + self.offset
        self.name = "ByteLevelTokenizer"

    def encode(self, text: str) -> List[int]:
        return [b + self.offset for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int]) -> str:
        raw = bytes([i - self.offset for i in ids if self.offset <= i < self.vocab_size])
        return raw.decode("utf-8", errors="replace")


class SentencePieceWrapper:
    """Thin wrapper around SentencePieceProcessor with consistent special IDs."""

    def __init__(self, model_path: str):
        import sentencepiece as spm  # type: ignore

        self.sp = spm.SentencePieceProcessor()
        if not self.sp.load(model_path):
            raise RuntimeError(f"Failed to load SentencePiece model from {model_path}")
        self.vocab_size = int(self.sp.get_piece_size())
        self.pad_id = int(self.sp.pad_id()) if self.sp.pad_id() >= 0 else 0
        self.bos_id = int(self.sp.bos_id()) if self.sp.bos_id() >= 0 else 1
        self.eos_id = int(self.sp.eos_id()) if self.sp.eos_id() >= 0 else 2
        self.unk_id = int(self.sp.unk_id()) if self.sp.unk_id() >= 0 else 3
        self.name = f"SentencePiece({Path(model_path).name})"

    def encode(self, text: str) -> List[int]:
        return list(self.sp.encode(text, out_type=int))

    def decode(self, ids: Sequence[int]) -> str:
        return str(self.sp.decode(list(ids)))


def build_tokenizer(spm_model: Optional[str]):
    if spm_model:
        try:
            tok = SentencePieceWrapper(spm_model)
            print(f"[Tokenizer] Loaded SentencePiece model: {spm_model} (vocab_size={tok.vocab_size})")
            return tok
        except ImportError:
            print("[Tokenizer] `sentencepiece` not installed; falling back to ByteLevelTokenizer (vocab=260).")
        except Exception as exc:
            print(f"[Tokenizer] Could not load `{spm_model}` ({exc}); falling back to ByteLevelTokenizer (vocab=260).")
    else:
        print("[Tokenizer] No --spm_model provided; using built-in ByteLevelTokenizer (vocab=260).")
    return ByteLevelTokenizer()


# ---------------------------------------------------------------------------
# 3. Lexical Shortlist Runtime Loader (Compatible with `shortlist_and_quant.py`)
# ---------------------------------------------------------------------------

class LexicalShortlist:
    """Runtime lookup for lexical shortlist JSON exported by `shortlist_and_quant.py`."""

    def __init__(
        self,
        vocab_size: int,
        special_ids: Sequence[int],
        global_top_ids: Sequence[int],
        table: Dict[int, List[int]],
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.vocab_size = int(vocab_size)
        self.special_ids = sorted(set(int(i) for i in special_ids))
        self.global_top_ids = [int(i) for i in global_top_ids]
        self.table = {int(k): [int(t) for t in v] for k, v in table.items()}
        self.meta = meta or {}

    @classmethod
    def load_json(cls, path: Path) -> "LexicalShortlist":
        if not path.is_file():
            raise FileNotFoundError(f"Shortlist JSON not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("meta", {})
        vocab_size = int(meta.get("vocab_size", 16384))
        special_ids = meta.get("special_ids", [0, 1, 2, 3])
        global_top_ids = data.get("global_top_ids", [])
        raw_table = data.get("shortlist", {})
        return cls(
            vocab_size=vocab_size,
            special_ids=special_ids,
            global_top_ids=global_top_ids,
            table={int(k): [int(t) for t in v] for k, v in raw_table.items()},
            meta=meta,
        )

    def build_sentence_shortlist(
        self,
        src_ids: Sequence[int],
        model_vocab_size: int,
        max_size: Optional[int] = None,
    ) -> List[int]:
        limit_vocab = min(self.vocab_size, model_vocab_size)
        seen = set()
        merged: List[int] = []

        def _add(tok: int) -> None:
            if tok not in seen and 0 <= tok < limit_vocab:
                seen.add(tok)
                merged.append(tok)

        for tok in self.special_ids:
            _add(tok)
        for s_tok in src_ids:
            for t_tok in self.table.get(int(s_tok), ()):
                _add(t_tok)
                if max_size is not None and len(merged) >= max_size:
                    return merged
        for tok in self.global_top_ids:
            _add(tok)
            if max_size is not None and len(merged) >= max_size:
                return merged
        return merged


# ---------------------------------------------------------------------------
# 4. Model Loading, EMA Restoration, QAT Unwrapping & Dynamic INT8 Quantization
# ---------------------------------------------------------------------------

def unwrap_qat_linears(module: nn.Module) -> int:
    """
    Replace `QATLinear` wrappers with plain `nn.Linear` while preserving exact
    Parameter references (keeps tied embeddings intact) so `quantize_dynamic`
    can quantize every linear layer cleanly.
    """
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QATLinear):
            plain = nn.Linear.__new__(nn.Linear)
            nn.Module.__init__(plain)
            plain.in_features = child.in_features
            plain.out_features = child.out_features
            plain.weight = child.weight
            plain.bias = child.bias
            setattr(module, name, plain)
            count += 1
        else:
            count += unwrap_qat_linears(child)
    return count


def quantize_model_dynamic_int8(model: DeepThinNMT) -> DeepThinNMT:
    """Apply CPU dynamic INT8 quantization to all Linear layers."""
    model_cpu = model.to("cpu").eval()
    if getattr(model_cpu, "qat_enabled", False):
        n_unwrapped = unwrap_qat_linears(model_cpu)
        model_cpu.qat_enabled = False
        print(f"[INT8] Unwrapped {n_unwrapped} QATLinear layers before dynamic INT8 quantization.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_model = torch.ao.quantization.quantize_dynamic(
            model_cpu, {nn.Linear}, dtype=torch.qint8
        )
    return q_model


def load_or_build_model(
    args: argparse.Namespace,
    tokenizer,
    device: torch.device,
) -> Tuple[DeepThinNMT, Dict[str, Any]]:
    """
    Load a `DeepThinNMT` from `--checkpoint` (restoring config, QAT state,
    optional EMA weights, and decoder_type) or construct an in-memory smoke
    model when `--dry_run` is set without `--checkpoint`.
    """
    meta: Dict[str, Any] = {
        "source": "in-memory-dry-run",
        "checkpoint": None,
        "step": None,
        "epoch": None,
        "qat_enabled_in_ckpt": False,
        "ema_applied": False,
        "int8_quantized": False,
    }

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "config" not in ckpt or "model_state_dict" not in ckpt:
            raise KeyError(
                f"Invalid checkpoint format in {ckpt_path}: expected keys 'config' and 'model_state_dict'."
            )

        cfg = NMTConfig.from_dict(ckpt["config"])
        model = DeepThinNMT(cfg)

        qat_in_ckpt = bool(ckpt.get("qat_enabled", False))
        if qat_in_ckpt:
            model.enable_qat(True)

        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        ema_applied = False
        if args.use_ema:
            ema_state = ckpt.get("ema_state_dict")
            if isinstance(ema_state, dict) and isinstance(ema_state.get("shadow"), dict) and ema_state["shadow"]:
                shadow = ema_state["shadow"]
                applied_cnt = 0
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if name in shadow:
                            param.data.copy_(shadow[name].to(device=param.device, dtype=param.dtype))
                            applied_cnt += 1
                ema_applied = applied_cnt > 0
                print(f"[EMA] Applied EMA shadow weights to {applied_cnt} parameter tensors (decay={ema_state.get('decay')}).")
            else:
                print("[EMA] Warning: --use_ema requested, but checkpoint has no `ema_state_dict`; using standard weights.")

        meta.update(
            {
                "source": "checkpoint",
                "checkpoint": str(ckpt_path),
                "step": ckpt.get("step"),
                "epoch": ckpt.get("epoch"),
                "best_loss": ckpt.get("best_loss"),
                "qat_enabled_in_ckpt": qat_in_ckpt,
                "ema_applied": ema_applied,
            }
        )
        print(
            f"[Checkpoint] Loaded {ckpt_path} | decoder={cfg.decoder_type} | "
            f"step={ckpt.get('step')} | epoch={ckpt.get('epoch')} | qat={qat_in_ckpt} | ema={ema_applied}"
        )
    else:
        if not args.dry_run:
            raise ValueError("Either --checkpoint <path.pt> or --dry_run must be specified.")
        torch.manual_seed(args.seed)
        cfg = NMTConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            decoder_type=args.decoder,
            share_enc_layers=args.share_enc_layers,
            ctc_upsample=args.ctc_upsample,
            ctc_refine_layers=args.ctc_refine_layers,
            max_len=args.max_len,
            dropout=0.0,
            pad_id=tokenizer.pad_id,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            unk_id=tokenizer.unk_id,
        )
        model = DeepThinNMT(cfg)
        print(
            f"[DryRun] Initialized in-memory smoke DeepThinNMT "
            f"(decoder={cfg.decoder_type}, enc={cfg.enc_layers}L, dec={cfg.dec_layers}L, "
            f"d={cfg.d_model}, ff={cfg.d_ff}, vocab={cfg.vocab_size})"
        )

    # Record parameter size BEFORE dynamic INT8 quantization (quantized modules pack weights)
    size_info = estimate_model_size(model)
    meta.update(
        {
            "decoder_type": model.cfg.decoder_type,
            "enc_layers": model.cfg.enc_layers,
            "dec_layers": model.cfg.dec_layers,
            "share_enc_layers": model.cfg.share_enc_layers,
            "d_model": model.cfg.d_model,
            "d_ff": model.cfg.d_ff,
            "n_heads": model.cfg.n_heads,
            "vocab_size": model.cfg.vocab_size,
            "unique_params": int(size_info["unique_params"]),
            "fp32_mb": round(float(size_info["fp32_mb"]), 2),
            "est_int8_mb": round(float(size_info["int8_mb"]), 2),
        }
    )

    model.eval()
    if args.int8:
        model = quantize_model_dynamic_int8(model)
        meta["int8_quantized"] = True
        print("[INT8] Applied CPU dynamic INT8 quantization (torch.qint8 on Linear layers).")
    else:
        model.to(device)

    return model, meta


# ---------------------------------------------------------------------------
# 5. Dataset Loaders (`--input_tsv`, `--flores200`, `--dry_run`)
# ---------------------------------------------------------------------------

def load_tsv_dataset(path: Path, max_samples: int = 0) -> List[Tuple[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation TSV file not found: {path}")
    pairs: List[Tuple[str, str]] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            parts = raw.split("\t")
            if len(parts) < 2:
                skipped += 1
                continue
            src, tgt = parts[0].strip(), parts[1].strip()
            if not src or not tgt:
                skipped += 1
                continue
            pairs.append((src, tgt))
            if max_samples > 0 and len(pairs) >= max_samples:
                break
    if not pairs:
        raise ValueError(f"No valid `src\\ttgt` pairs loaded from {path}")
    print(f"[Dataset] Loaded {len(pairs)} pairs from TSV: {path} (skipped {skipped}).")
    return pairs


def load_flores200_dataset(
    src_lang: str,
    tgt_lang: str,
    split: str = "devtest",
    max_samples: int = 0,
) -> List[Tuple[str, str]]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `datasets` is not installed, so `--flores200` cannot download FLORES-200.\n"
            "Install it with: `pip install datasets`\n"
            "Or evaluate offline using `--input_tsv <path.tsv>` or `--dry_run`."
        ) from exc

    print(f"[Dataset] Loading FLORES-200 ({split}): {src_lang} -> {tgt_lang} via Hugging Face `datasets`...")
    ds = None
    last_err: Optional[Exception] = None
    load_attempts = [
        ("facebook/flores", f"{src_lang}-{tgt_lang}", split),
        ("facebook/flores", "all", split),
        ("openlanguagedata/flores_plus", f"{src_lang}-{tgt_lang}", split),
    ]
    for repo_id, config_name, sp in load_attempts:
        try:
            ds = load_dataset(repo_id, config_name, split=sp)
            break
        except Exception as err:
            last_err = err

    if ds is None:
        raise RuntimeError(
            f"Failed to load FLORES-200 ({src_lang} -> {tgt_lang}, split={split}). "
            f"Last error: {last_err}"
        )

    src_col = f"sentence_{src_lang}"
    tgt_col = f"sentence_{tgt_lang}"
    if src_col not in ds.column_names or tgt_col not in ds.column_names:
        raise KeyError(
            f"Expected columns `{src_col}` and `{tgt_col}` in FLORES-200 dataset, "
            f"found: {ds.column_names[:10]}..."
        )

    pairs: List[Tuple[str, str]] = []
    for row in ds:
        src = str(row[src_col]).strip()
        tgt = str(row[tgt_col]).strip()
        if src and tgt:
            pairs.append((src, tgt))
            if max_samples > 0 and len(pairs) >= max_samples:
                break
    print(f"[Dataset] Loaded {len(pairs)} FLORES-200 `{split}` pairs ({src_lang} -> {tgt_lang}).")
    return pairs


def load_eval_pairs(args: argparse.Namespace) -> Tuple[List[Tuple[str, str]], str]:
    if args.input_tsv:
        pairs = load_tsv_dataset(Path(args.input_tsv), max_samples=args.max_samples)
        return pairs, f"tsv:{Path(args.input_tsv).name}"
    if args.flores200:
        pairs = load_flores200_dataset(
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            split=args.flores_split,
            max_samples=args.max_samples,
        )
        return pairs, f"flores200:{args.flores_split}({args.src_lang}->{args.tgt_lang})"
    if args.dry_run:
        # Support reversed direction if user requests zho -> eng
        if args.src_lang.startswith("zho") and args.tgt_lang.startswith("eng"):
            pairs = [(zh, en) for en, zh in BUILTIN_EN_ZH_PAIRS]
            name = "builtin_dry_run_zh_en(16)"
        else:
            pairs = list(BUILTIN_EN_ZH_PAIRS)
            name = "builtin_dry_run_en_zh(16)"
        if args.max_samples > 0:
            pairs = pairs[: args.max_samples]
        print(f"[Dataset] Using built-in `{name}` ({len(pairs)} real bilingual pairs).")
        return pairs, name
    raise ValueError("Please specify an evaluation dataset: `--input_tsv`, `--flores200`, or `--dry_run`.")


# ---------------------------------------------------------------------------
# 6. Quality Metrics: `sacrebleu` (Priority) + Zero-Dependency `[builtin]`
# ---------------------------------------------------------------------------

_CJK_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]|"
    r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|"
    r"[^\sA-Za-z0-9\u4e00-\u9fff\u3400-\u4dbf\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]"
)


def _tokenize_for_eval(text: str) -> List[str]:
    """CJK-aware word/character tokenizer for zero-dependency BLEU-4 & chrF++."""
    return _CJK_TOKEN_RE.findall(text.strip())


def _extract_ngrams(seq: Sequence[str], n: int) -> Counter:
    if len(seq) < n:
        return Counter()
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def compute_builtin_bleu4(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """
    Zero-dependency corpus-level BLEU-4 (0..100 scale) with CJK-aware tokenization
    and exponential smoothing on zero higher-order matches (sacrebleu `exp` style).
    """
    clipped = [0] * 4
    totals = [0] * 4
    hyp_len = 0
    ref_len = 0

    for hyp, ref in zip(hypotheses, references):
        h_toks = _tokenize_for_eval(hyp)
        r_toks = _tokenize_for_eval(ref)
        hyp_len += len(h_toks)
        ref_len += len(r_toks)

        for n in range(1, 5):
            h_ng = _extract_ngrams(h_toks, n)
            r_ng = _extract_ngrams(r_toks, n)
            totals[n - 1] += sum(h_ng.values())
            for ng, cnt in h_ng.items():
                clipped[n - 1] += min(cnt, r_ng.get(ng, 0))

    if hyp_len == 0 or ref_len == 0:
        return 0.0

    # Brevity Penalty
    if hyp_len < ref_len:
        bp = math.exp(1.0 - float(ref_len) / float(hyp_len))
    else:
        bp = 1.0

    # Smoothed geometric mean of 1..4-gram precisions
    log_prec_sum = 0.0
    smooth_val = 1.0
    for n in range(4):
        if totals[n] == 0:
            p_n = 0.0
        elif clipped[n] == 0:
            smooth_val *= 2.0
            p_n = 1.0 / (smooth_val * totals[n])
        else:
            p_n = clipped[n] / float(totals[n])
        if p_n <= 0.0:
            return 0.0
        log_prec_sum += 0.25 * math.log(p_n)

    return 100.0 * bp * math.exp(log_prec_sum)


def compute_builtin_chrf_pp(
    hypotheses: Sequence[str],
    references: Sequence[str],
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """
    Zero-dependency corpus-level chrF++ (0..100 scale):
    char n-grams 1..6 (whitespace removed) + word n-grams 1..2, F_beta with beta=2.
    """
    beta_sq = beta * beta
    char_matches = [0] * char_order
    char_hyp_tot = [0] * char_order
    char_ref_tot = [0] * char_order

    word_matches = [0] * word_order
    word_hyp_tot = [0] * word_order
    word_ref_tot = [0] * word_order

    for hyp, ref in zip(hypotheses, references):
        h_chars = list(re.sub(r"\s+", "", hyp))
        r_chars = list(re.sub(r"\s+", "", ref))
        for n in range(1, char_order + 1):
            h_ng = _extract_ngrams(h_chars, n)
            r_ng = _extract_ngrams(r_chars, n)
            char_hyp_tot[n - 1] += sum(h_ng.values())
            char_ref_tot[n - 1] += sum(r_ng.values())
            for ng, cnt in h_ng.items():
                char_matches[n - 1] += min(cnt, r_ng.get(ng, 0))

        h_words = _tokenize_for_eval(hyp)
        r_words = _tokenize_for_eval(ref)
        for n in range(1, word_order + 1):
            h_ng = _extract_ngrams(h_words, n)
            r_ng = _extract_ngrams(r_words, n)
            word_hyp_tot[n - 1] += sum(h_ng.values())
            word_ref_tot[n - 1] += sum(r_ng.values())
            for ng, cnt in h_ng.items():
                word_matches[n - 1] += min(cnt, r_ng.get(ng, 0))

    avg_p = 0.0
    avg_r = 0.0
    total_orders = char_order + word_order

    for n in range(char_order):
        if char_hyp_tot[n] > 0:
            avg_p += char_matches[n] / float(char_hyp_tot[n])
        if char_ref_tot[n] > 0:
            avg_r += char_matches[n] / float(char_ref_tot[n])

    for n in range(word_order):
        if word_hyp_tot[n] > 0:
            avg_p += word_matches[n] / float(word_hyp_tot[n])
        if word_ref_tot[n] > 0:
            avg_r += word_matches[n] / float(word_ref_tot[n])

    avg_p /= float(total_orders)
    avg_r /= float(total_orders)

    denom = beta_sq * avg_p + avg_r
    if denom == 0.0:
        return 0.0
    return 100.0 * (1.0 + beta_sq) * avg_p * avg_r / denom


def compute_quality_metrics(
    sources: Sequence[str],
    hypotheses: Sequence[str],
    references: Sequence[str],
    tgt_lang: str,
    use_comet: bool = False,
    comet_model_name: str = "Unbabel/wmt22-comet-da",
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}

    # 1. chrF++ & BLEU (prefer sacrebleu, fallback to [builtin])
    try:
        import sacrebleu  # type: ignore

        is_zh = tgt_lang.lower().startswith(("zh", "zho"))
        bleu_metric = sacrebleu.metrics.BLEU(tokenize="zh" if is_zh else "13a")
        chrf_metric = sacrebleu.metrics.CHRF(word_order=2)
        bleu_res = bleu_metric.corpus_score(list(hypotheses), [list(references)])
        chrf_res = chrf_metric.corpus_score(list(hypotheses), [list(references)])
        result["backend"] = "sacrebleu"
        result["backend_tag"] = "[sacrebleu]"
        result["chrf_pp"] = round(float(chrf_res.score), 2)
        result["bleu"] = round(float(bleu_res.score), 2)
        result["bleu_signature"] = str(bleu_metric.get_signature())
        result["chrf_signature"] = str(chrf_metric.get_signature())
    except ImportError:
        chrf_score = compute_builtin_chrf_pp(hypotheses, references)
        bleu_score = compute_builtin_bleu4(hypotheses, references)
        result["backend"] = "builtin"
        result["backend_tag"] = "[builtin]"
        result["chrf_pp"] = round(float(chrf_score), 2)
        result["bleu"] = round(float(bleu_score), 2)
        result["bleu_signature"] = "builtin:bleu4+cjk-tok+exp-smooth"
        result["chrf_signature"] = "builtin:chrf++(c6,w2,b2)"

    # 2. Optional COMET (`--comet`)
    if use_comet:
        try:
            from comet import download_model, load_from_checkpoint  # type: ignore

            print(f"[COMET] Loading `{comet_model_name}`...")
            model_path = download_model(comet_model_name)
            comet_model = load_from_checkpoint(model_path)
            data = [
                {"src": s, "mt": h, "ref": r}
                for s, h, r in zip(sources, hypotheses, references)
            ]
            gpus = 1 if torch.cuda.is_available() else 0
            out = comet_model.predict(data, batch_size=8, gpus=gpus)
            sys_score = float(out.system_score if hasattr(out, "system_score") else out[1])
            result["comet"] = round(sys_score * 100.0 if sys_score <= 1.0 else sys_score, 2)
            result["comet_status"] = f"ok ({comet_model_name})"
        except ImportError:
            print("[COMET] `unbabel-comet` is not installed (`pip install unbabel-comet`); skipping COMET.")
            result["comet"] = None
            result["comet_status"] = "skipped (unbabel-comet not installed)"
        except Exception as exc:
            print(f"[COMET] Failed to run COMET ({exc}); skipping.")
            result["comet"] = None
            result["comet_status"] = f"error ({exc})"
    else:
        result["comet"] = None
        result["comet_status"] = "disabled"

    return result


# ---------------------------------------------------------------------------
# 7. Latency Statistics & Batch=1 Evaluation Loop
# ---------------------------------------------------------------------------

def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (q in [0, 100]) without external dependencies."""
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def sanitize_token_ids(
    ids: List[int],
    vocab_size: int,
    unk_id: int,
    max_len: int,
) -> Tuple[List[int], int]:
    """Truncate to `max_len` and clamp out-of-range IDs to `unk_id` (for small smoke ckpts)."""
    ids = ids[:max_len]
    safe_unk = unk_id if 0 <= unk_id < vocab_size else 0
    clamped = 0
    out: List[int] = []
    for tok in ids:
        if 0 <= tok < vocab_size:
            out.append(tok)
        else:
            out.append(safe_unk)
            clamped += 1
    if not out:
        out = [safe_unk]
    return out, clamped


@torch.inference_mode()
def run_evaluation(
    model: DeepThinNMT,
    tokenizer,
    pairs: Sequence[Tuple[str, str]],
    device: torch.device,
    max_new_tokens: int = 64,
    warmup: int = 2,
    shortlist: Optional[LexicalShortlist] = None,
    shortlist_max_size: Optional[int] = None,
) -> Tuple[List[str], Dict[str, Any], List[Dict[str, Any]]]:
    cfg = model.cfg
    eval_device = torch.device("cpu") if next(iter(model.parameters()), torch.empty(0)).device.type == "cpu" else device

    if shortlist is not None and cfg.decoder_type != "ssru":
        print(f"[Shortlist] Notice: loaded shortlist is only used by `ssru` decoder (current: `{cfg.decoder_type}`).")

    # Pre-encode source sentences (keeps tokenization overhead clear from model timing,
    # while checking vocab compatibility once up front).
    encoded_srcs: List[List[int]] = []
    total_clamped = 0
    for src_text, _ in pairs:
        raw_ids = tokenizer.encode(src_text)
        safe_ids, n_clamped = sanitize_token_ids(raw_ids, cfg.vocab_size, cfg.unk_id, cfg.max_len)
        total_clamped += n_clamped
        encoded_srcs.append(safe_ids)

    if total_clamped > 0:
        print(
            f"[Vocab Notice] Model vocab_size ({cfg.vocab_size}) < tokenizer vocab_size ({tokenizer.vocab_size}); "
            f"mapped {total_clamped} out-of-range source token IDs to unk_id={cfg.unk_id} for inference compatibility."
        )

    def _get_shortlist_tensor(src_ids: List[int]) -> Optional[torch.Tensor]:
        if shortlist is None or cfg.decoder_type != "ssru":
            return None
        sl_ids = shortlist.build_sentence_shortlist(
            src_ids,
            model_vocab_size=cfg.vocab_size,
            max_size=shortlist_max_size,
        )
        if not sl_ids:
            return None
        return torch.tensor(sl_ids, dtype=torch.long, device=eval_device)

    # Warmup passes (not recorded in latency stats)
    n_warmup = min(max(0, warmup), len(encoded_srcs))
    for i in range(n_warmup):
        src_t = torch.tensor([encoded_srcs[i]], dtype=torch.long, device=eval_device)
        sl_t = _get_shortlist_tensor(encoded_srcs[i])
        model.translate_greedy(src_t, max_new_tokens=max_new_tokens, shortlist_ids=sl_t)

    # Timed batch=1 evaluation loop
    hypotheses: List[str] = []
    enc_ms_list: List[float] = []
    dec_ms_list: List[float] = []
    total_ms_list: List[float] = []
    out_token_counts: List[int] = []
    sl_sizes: List[int] = []
    sample_records: List[Dict[str, Any]] = []

    wall_start = time.perf_counter()
    for idx, ((src_text, ref_text), src_ids) in enumerate(zip(pairs, encoded_srcs)):
        src_t = torch.tensor([src_ids], dtype=torch.long, device=eval_device)
        sl_t = _get_shortlist_tensor(src_ids)
        if sl_t is not None:
            sl_sizes.append(int(sl_t.numel()))

        t0 = time.perf_counter()
        pred_ids, t_enc, t_dec = model.translate_greedy(
            src_t, max_new_tokens=max_new_tokens, shortlist_ids=sl_t
        )
        t_e2e = time.perf_counter() - t0

        hyp_text = tokenizer.decode(pred_ids)
        hypotheses.append(hyp_text)

        enc_ms = t_enc * 1000.0
        dec_ms = t_dec * 1000.0
        total_ms = max(t_e2e * 1000.0, enc_ms + dec_ms)

        enc_ms_list.append(enc_ms)
        dec_ms_list.append(dec_ms)
        total_ms_list.append(total_ms)
        out_token_counts.append(len(pred_ids))

        sample_records.append(
            {
                "idx": idx,
                "src": src_text,
                "ref": ref_text,
                "hyp": hyp_text,
                "src_tokens": len(src_ids),
                "out_tokens": len(pred_ids),
                "enc_ms": round(enc_ms, 3),
                "dec_ms": round(dec_ms, 3),
                "total_ms": round(total_ms, 3),
            }
        )

    wall_sec = time.perf_counter() - wall_start
    sorted_totals = sorted(total_ms_list)
    total_infer_sec = sum(total_ms_list) / 1000.0
    total_out_tokens = sum(out_token_counts)

    mean_enc = sum(enc_ms_list) / max(1, len(enc_ms_list))
    mean_dec = sum(dec_ms_list) / max(1, len(dec_ms_list))
    mean_tot = sum(total_ms_list) / max(1, len(total_ms_list))

    latency_stats: Dict[str, Any] = {
        "num_sentences": len(pairs),
        "warmup_runs": n_warmup,
        "p50_ms": round(percentile(sorted_totals, 50.0), 2),
        "p95_ms": round(percentile(sorted_totals, 95.0), 2),
        "mean_total_ms": round(mean_tot, 2),
        "mean_enc_ms": round(mean_enc, 2),
        "mean_dec_ms": round(mean_dec, 2),
        "enc_share_pct": round(100.0 * mean_enc / max(1e-9, mean_enc + mean_dec), 1),
        "dec_share_pct": round(100.0 * mean_dec / max(1e-9, mean_enc + mean_dec), 1),
        "total_out_tokens": int(total_out_tokens),
        "avg_out_tokens": round(total_out_tokens / max(1, len(pairs)), 1),
        "throughput_tok_s": round(total_out_tokens / max(1e-9, total_infer_sec), 1),
        "wall_time_sec": round(wall_sec, 3),
        "avg_shortlist_size": round(sum(sl_sizes) / len(sl_sizes), 1) if sl_sizes else None,
        "clamped_src_tokens": total_clamped,
    }
    return hypotheses, latency_stats, sample_records


# ---------------------------------------------------------------------------
# 8. Markdown Summary Formatter & CLI
# ---------------------------------------------------------------------------

def format_markdown_summary(report: Dict[str, Any]) -> str:
    m = report["model"]
    q = report["quality"]
    lat = report["latency"]
    env = report["env"]

    quant_str = "INT8 (dynamic)" if m["int8_quantized"] else ("QAT-FP32" if m["qat_enabled_in_ckpt"] else "FP32")
    sl_str = (
        f"Yes (avg {lat['avg_shortlist_size']})"
        if lat.get("avg_shortlist_size") is not None
        else "No"
    )
    comet_str = f"{q['comet']:.2f}" if q.get("comet") is not None else q.get("comet_status", "disabled")
    backend_tag = q["backend_tag"]

    lines = [
        "",
        "### Pan NMT Evaluation Summary",
        "",
        "| Dimension | Metric | Value |",
        "| :--- | :--- | :--- |",
        f"| **Model** | Source / Decoder | `{m['source']}` / `{m['decoder_type']}` (enc={m['enc_layers']}L, dec={m['dec_layers']}L, d={m['d_model']}) |",
        f"| **Model** | Params / Footprint | {m['unique_params']:,} ({m['unique_params']/1e6:.2f}M) · FP32 {m['fp32_mb']:.2f} MB · Est. INT8 {m['est_int8_mb']:.2f} MB |",
        f"| **Runtime** | Quant / EMA / Shortlist | {quant_str} · EMA={m['ema_applied']} · Shortlist={sl_str} |",
        f"| **Runtime** | Device / Threads / Tokenizer | {env['device']} · {env['num_threads']} threads · `{env['tokenizer']}` |",
        f"| **Dataset** | Split / Samples | `{env['dataset']}` ({lat['num_sentences']} sentences, avg {lat['avg_out_tokens']} out tok) |",
        f"| **Quality** | chrF++ {backend_tag} | **{q['chrf_pp']:.2f}** |",
        f"| **Quality** | BLEU {backend_tag} | **{q['bleu']:.2f}** |",
        f"| **Quality** | COMET | {comet_str} |",
        f"| **Latency (batch=1)** | P50 / P95 End-to-End | **{lat['p50_ms']:.2f} ms** / **{lat['p95_ms']:.2f} ms** (mean {lat['mean_total_ms']:.2f} ms) |",
        f"| **Latency (batch=1)** | Encoder / Decoder Mean | {lat['mean_enc_ms']:.2f} ms ({lat['enc_share_pct']:.1f}%) / {lat['mean_dec_ms']:.2f} ms ({lat['dec_share_pct']:.1f}%) |",
        f"| **Throughput** | Overall Generation Speed | **{lat['throughput_tok_s']:.1f} tok/s** ({lat['total_out_tokens']} tok in {lat['wall_time_sec']:.2f}s wall) |",
        "",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pan Lightweight NMT Evaluation & Batch=1 CPU Latency Benchmark (`eval.py`)"
    )

    # Model & Tokenizer
    p.add_argument("--checkpoint", type=str, default=None, help="Path to train.py checkpoint (.pt)")
    p.add_argument("--use_ema", action="store_true", help="Load EMA shadow weights from checkpoint if present")
    p.add_argument("--spm_model", type=str, default=None, help="Optional SentencePiece .model path")
    p.add_argument("--shortlist", type=str, default=None, help="Optional lexical shortlist JSON for SSRU decoding")
    p.add_argument("--shortlist_max_size", type=int, default=None, help="Optional cap on per-sentence shortlist size")
    p.add_argument("--int8", action="store_true", help="Apply CPU dynamic INT8 quantization before evaluation")

    # Datasets
    p.add_argument("--input_tsv", type=str, default=None, help="Path to 2-column `src\\ttgt` TSV evaluation file")
    p.add_argument("--flores200", action="store_true", help="Evaluate on FLORES-200 via Hugging Face `datasets`")
    p.add_argument("--flores_split", type=str, default="devtest", help="FLORES-200 split (default: devtest)")
    p.add_argument("--src_lang", type=str, default="eng_Latn", help="Source language code (default: eng_Latn)")
    p.add_argument("--tgt_lang", type=str, default="zho_Hans", help="Target language code (default: zho_Hans)")
    p.add_argument("--dry_run", action="store_true", help="Run zero-dependency end-to-end eval on 16 built-in EN-ZH pairs")
    p.add_argument("--max_samples", type=int, default=0, help="Limit number of evaluated sentences (0 = all)")

    # Dry-run fallback model architecture (ignored when --checkpoint is provided)
    p.add_argument("--decoder", choices=list(VALID_DECODER_TYPES), default="ssru")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--enc_layers", type=int, default=6)
    p.add_argument("--dec_layers", type=int, default=1)
    p.add_argument("--share_enc_layers", action="store_true")
    p.add_argument("--ctc_upsample", type=int, default=2)
    p.add_argument("--ctc_refine_layers", type=int, default=1)
    p.add_argument("--max_len", type=int, default=256)

    # Decoding, Metrics & Runtime
    p.add_argument("--max_new_tokens", type=int, default=64, help="Max generated tokens per sentence for SSRU")
    p.add_argument("--warmup", type=int, default=2, help="Warmup sentences before timing")
    p.add_argument("--comet", action="store_true", help="Compute COMET score if `unbabel-comet` is installed")
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-comet-da", help="COMET model name")
    p.add_argument("--num_threads", type=int, default=4, help="PyTorch CPU intra-op threads")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Target device")
    p.add_argument("--report_json", type=str, default=None, help="Optional path to export structured JSON report")
    p.add_argument("--show_samples", type=int, default=3, help="Number of sample translations to print (0 = none)")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    if args.int8 or args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[Env] Device: {device} | PyTorch: {torch.__version__} | "
        f"Threads: {torch.get_num_threads()} / CPUs: {os.cpu_count()}"
    )

    # 1. Load tokenizer, dataset, optional shortlist, and model
    tokenizer = build_tokenizer(args.spm_model)
    pairs, dataset_name = load_eval_pairs(args)

    shortlist: Optional[LexicalShortlist] = None
    if args.shortlist:
        shortlist = LexicalShortlist.load_json(Path(args.shortlist))
        print(
            f"[Shortlist] Loaded {args.shortlist} "
            f"(entries={len(shortlist.table)}, global_top={len(shortlist.global_top_ids)}, vocab={shortlist.vocab_size})"
        )

    model, model_meta = load_or_build_model(args, tokenizer, device)

    # 2. Run batch=1 inference & latency profiling
    hypotheses, latency_stats, sample_records = run_evaluation(
        model=model,
        tokenizer=tokenizer,
        pairs=pairs,
        device=device,
        max_new_tokens=args.max_new_tokens,
        warmup=args.warmup,
        shortlist=shortlist,
        shortlist_max_size=args.shortlist_max_size,
    )

    # 3. Compute quality metrics
    sources = [s for s, _ in pairs]
    references = [r for _, r in pairs]
    quality_stats = compute_quality_metrics(
        sources=sources,
        hypotheses=hypotheses,
        references=references,
        tgt_lang=args.tgt_lang,
        use_comet=args.comet,
        comet_model_name=args.comet_model,
    )

    # 4. Assemble report
    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "env": {
            "device": str(device),
            "pytorch_version": torch.__version__,
            "num_threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count(),
            "tokenizer": tokenizer.name,
            "dataset": dataset_name,
            "src_lang": args.src_lang,
            "tgt_lang": args.tgt_lang,
        },
        "model": model_meta,
        "quality": quality_stats,
        "latency": latency_stats,
        "samples": sample_records[: max(args.show_samples, 16)],
    }

    # 5. Print Markdown table & sample outputs
    print(format_markdown_summary(report))

    if args.show_samples > 0:
        k = min(args.show_samples, len(sample_records))
        print(f"Sample Outputs (first {k}):")
        for rec in sample_records[:k]:
            hyp_preview = rec["hyp"].replace("\n", "\\n")
            if len(hyp_preview) > 100:
                hyp_preview = hyp_preview[:97] + "..."
            print(f"  [{rec['idx']}] ({rec['total_ms']:.1f}ms, {rec['out_tokens']} tok)")
            print(f"      SRC: {rec['src']}")
            print(f"      REF: {rec['ref']}")
            print(f"      HYP: {hyp_preview}")

    # 6. Export structured JSON report if requested
    if args.report_json:
        out_path = Path(args.report_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[Report] Exported structured JSON report to {out_path}")


if __name__ == "__main__":
    main()
