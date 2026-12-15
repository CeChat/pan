#!/usr/bin/env python3
"""
Pan Lightweight NMT Training & Smoke-Testing Entrypoint (`train.py`)

Supports:
  - `--mode smoke` : Built-in synthetic phrase reordering task for fast convergence checks.
  - `--mode train` : Real parallel corpus training (TSV / JSONL) with SentencePiece `.model`
                     or zero-dependency automatic fallback to UTF-8 ByteLevelTokenizer.
  - Modern training stack:
      * LengthBucketSampler
      * Cosine Warmup LR schedule
      * Label Smoothing (CE for SSRU; optional uniform smoothing for CTC / CTC-Refine)
      * Gradient accumulation (`--grad_accum`)
      * Optional EMA weights (`--ema` / `--ema_decay`)
      * Checkpoint save & resume (`--save_dir` / `--resume`)
      * Quantization-Aware Training (`--qat`)
      * Automatic CUDA BF16/FP16 AMP (with GradScaler for FP16) & CPU BF16 (`--bf16`)
  - Single-command Colab execution:
      `colab run --gpu T4 train.py -- --mode train --train_data data.tsv --decoder ssru ...`
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

# Ensure sibling `model.py` is always importable regardless of working directory
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from model import (  # noqa: E402
    DeepThinNMT,
    NMTConfig,
    VALID_DECODER_TYPES,
    estimate_model_size,
)


# ---------------------------------------------------------------------------
# 1. Tokenizers (SentencePiece with Zero-Dependency Byte-Level Fallback)
# ---------------------------------------------------------------------------

class ByteLevelTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer (vocab_size = 260, 0 UNK for any language)."""

    def __init__(self, pad_id: int = 0, bos_id: int = 1, eos_id: int = 2, unk_id: int = 3):
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.offset = 4
        self.vocab_size = 256 + self.offset

    def encode(self, text: str) -> List[int]:
        return [b + self.offset for b in text.encode("utf-8")]

    def decode(self, ids: List[int]) -> str:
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

    def encode(self, text: str) -> List[int]:
        return list(self.sp.encode(text, out_type=int))

    def decode(self, ids: List[int]) -> str:
        return str(self.sp.decode(ids))


def build_tokenizer(spm_model: Optional[str]):
    if spm_model:
        try:
            tok = SentencePieceWrapper(spm_model)
            print(f"[Tokenizer] Loaded SentencePiece model: {spm_model} (vocab_size={tok.vocab_size})")
            return tok
        except ImportError:
            print("[Tokenizer] `sentencepiece` not installed; falling back to built-in ByteLevelTokenizer (vocab=260).")
        except Exception as exc:
            print(f"[Tokenizer] Could not load `{spm_model}` ({exc}); falling back to ByteLevelTokenizer (vocab=260).")
    else:
        print("[Tokenizer] No --spm_model provided; using built-in ByteLevelTokenizer (vocab=260).")
    return ByteLevelTokenizer()


# ---------------------------------------------------------------------------
# 2. Datasets, LengthBucketSampler & Collate
# ---------------------------------------------------------------------------

class SyntheticReorderDataset(Dataset):
    """
    Synthetic phrase-reordering + token-shift task (simulating global structural reordering).
    Used for fast CPU/GPU convergence smoke tests.
    """

    def __init__(
        self,
        n_samples: int = 1024,
        vocab_size: int = 128,
        min_len: int = 8,
        max_len: int = 16,
        seed: int = 42,
    ):
        rng = random.Random(seed)
        self.pairs: List[Tuple[List[int], List[int]]] = []
        low_tok = 4
        high_tok = vocab_size - 2
        span = high_tok - low_tok + 1
        for _ in range(n_samples):
            length = rng.randint(min_len, max_len)
            src = [rng.randint(low_tok, high_tok) for _ in range(length)]
            mid = length // 2
            reordered = src[mid:] + src[:mid]
            tgt = [((tok - low_tok + 7) % span) + low_tok for tok in reordered]
            self.pairs.append((src, tgt))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.pairs[idx]


class ParallelTextDataset(Dataset):
    """Loads parallel sentence pairs from TSV (`src\\ttgt`) or JSONL (`{"src": ..., "tgt": ...}`)."""

    def __init__(
        self,
        path: str,
        tokenizer,
        max_len: int = 256,
        src_key: str = "src",
        tgt_key: str = "tgt",
        ctc_upsample: Optional[int] = None,
    ):
        self.pairs: List[Tuple[List[int], List[int]]] = []
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Parallel corpus file not found: {path}")

        is_jsonl = file_path.suffix.lower() in {".jsonl", ".json"}
        skipped = 0
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if is_jsonl or line.startswith("{"):
                    obj = json.loads(line)
                    src_txt = str(obj.get(src_key, "")).strip()
                    tgt_txt = str(obj.get(tgt_key, "")).strip()
                else:
                    parts = line.split("\t")
                    if len(parts) < 2:
                        skipped += 1
                        continue
                    src_txt, tgt_txt = parts[0].strip(), parts[1].strip()

                if not src_txt or not tgt_txt:
                    skipped += 1
                    continue

                src_ids = tokenizer.encode(src_txt)[:max_len]
                tgt_ids = tokenizer.encode(tgt_txt)[:max_len]
                if not src_ids or not tgt_ids:
                    skipped += 1
                    continue
                if ctc_upsample is not None and len(tgt_ids) > len(src_ids) * ctc_upsample:
                    # Truncate target to satisfy CTC input_length >= target_length
                    tgt_ids = tgt_ids[: len(src_ids) * ctc_upsample]
                self.pairs.append((src_ids, tgt_ids))

        if not self.pairs:
            raise ValueError(f"No valid parallel pairs loaded from {path}")
        print(f"[Dataset] Loaded {len(self.pairs):,} pairs from {path} (skipped {skipped}).")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.pairs[idx]


class LengthBucketSampler(Sampler[List[int]]):
    """Groups examples of similar lengths into batches to minimize padding overhead."""

    def __init__(self, lengths: List[int], batch_size: int, shuffle: bool = True, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        # Add small jitter before sorting when shuffling so bucket boundaries vary across epochs
        if self.shuffle:
            indices = sorted(
                range(len(self.lengths)),
                key=lambda i: self.lengths[i] + rng.uniform(-1.5, 1.5),
            )
        else:
            indices = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])

        batches = [indices[i : i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_nmt(
    batch: List[Tuple[List[int], List[int]]],
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
):
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    b = len(batch)

    src = torch.full((b, max_s), pad_id, dtype=torch.long)
    tgt_in = torch.full((b, max_t + 1), pad_id, dtype=torch.long)
    tgt_out = torch.full((b, max_t + 1), pad_id, dtype=torch.long)
    tgt_raw = torch.full((b, max_t), pad_id, dtype=torch.long)
    src_lens = torch.zeros(b, dtype=torch.long)
    tgt_lens = torch.zeros(b, dtype=torch.long)

    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_in[i, 0] = bos_id
        tgt_in[i, 1 : len(t) + 1] = torch.tensor(t, dtype=torch.long)
        tgt_out[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        tgt_out[i, len(t)] = eos_id
        tgt_raw[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        src_lens[i] = len(s)
        tgt_lens[i] = len(t)

    src_mask = src.ne(pad_id)
    return src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens


# ---------------------------------------------------------------------------
# 3. LR Schedule, EMA, Loss Computation & Checkpointing
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Exponential Moving Average of model parameters (tracks unique parameter tensors)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(param.device, dtype=param.dtype))

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, object]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, object], device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        loaded_shadow = state.get("shadow", {})
        if isinstance(loaded_shadow, dict):
            self.shadow = {k: v.to(device) for k, v in loaded_shadow.items()}


def compute_ctc_loss(
    logits: torch.Tensor,
    tgt_raw: torch.Tensor,
    src_lens: torch.Tensor,
    tgt_lens: torch.Tensor,
    ctc_upsample: int,
    ctc_loss_fn: nn.CTCLoss,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)  # [B, T_up, V]
    in_lens = (src_lens * ctc_upsample).to(logits.device)
    loss = ctc_loss_fn(log_probs.transpose(0, 1), tgt_raw, in_lens, tgt_lens.to(logits.device))
    if label_smoothing > 0.0:
        # Uniform smoothing term over valid upsampled frames
        t_up = log_probs.size(1)
        frame_mask = torch.arange(t_up, device=logits.device).unsqueeze(0) < in_lens.unsqueeze(1)
        smooth_loss = -(log_probs.mean(dim=-1) * frame_mask).sum() / frame_mask.sum().clamp(min=1)
        loss = (1.0 - label_smoothing) * loss + label_smoothing * smooth_loss
    return loss


def compute_batch_loss(
    model: DeepThinNMT,
    batch,
    device: torch.device,
    ctc_loss_fn: nn.CTCLoss,
    label_smoothing: float,
    refine_loss_weight: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens = batch
    src = src.to(device, non_blocking=True)
    src_mask = src_mask.to(device, non_blocking=True)
    tgt_in = tgt_in.to(device, non_blocking=True)
    tgt_out = tgt_out.to(device, non_blocking=True)
    tgt_raw = tgt_raw.to(device, non_blocking=True)

    metrics: Dict[str, float] = {}
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        if model.cfg.decoder_type == "ssru":
            logits = model.forward_ssru(src, tgt_in, src_mask=src_mask)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=model.cfg.pad_id,
                label_smoothing=label_smoothing,
            )
        elif model.cfg.decoder_type == "ctc":
            logits = model.forward_ctc(src, src_mask=src_mask)
            loss = compute_ctc_loss(
                logits, tgt_raw, src_lens, tgt_lens, model.cfg.ctc_upsample, ctc_loss_fn, label_smoothing
            )
        elif model.cfg.decoder_type == "ctc_refine":
            logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)
            loss1 = compute_ctc_loss(
                logits1, tgt_raw, src_lens, tgt_lens, model.cfg.ctc_upsample, ctc_loss_fn, label_smoothing
            )
            loss2 = compute_ctc_loss(
                logits2, tgt_raw, src_lens, tgt_lens, model.cfg.ctc_upsample, ctc_loss_fn, label_smoothing
            )
            loss = loss1 + refine_loss_weight * loss2
            metrics["loss_step1"] = float(loss1.detach().item())
            metrics["loss_step2"] = float(loss2.detach().item())
        else:
            raise ValueError(f"Unsupported decoder_type: {model.cfg.decoder_type}")

    metrics["loss"] = float(loss.detach().item())
    return loss, metrics


def save_checkpoint(
    path: Path,
    model: DeepThinNMT,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    ema: Optional[ModelEMA],
    step: int,
    epoch: int,
    best_loss: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "step": step,
        "epoch": epoch,
        "best_loss": best_loss,
        "qat_enabled": model.qat_enabled,
        "args": vars(args),
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


@torch.inference_mode()
def evaluate_loader(
    model: DeepThinNMT,
    loader: DataLoader,
    device: torch.device,
    ctc_loss_fn: nn.CTCLoss,
    label_smoothing: float,
    refine_loss_weight: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        loss, _ = compute_batch_loss(
            model, batch, device, ctc_loss_fn, label_smoothing, refine_loss_weight, amp_enabled, amp_dtype
        )
        total_loss += float(loss.item())
        n_batches += 1
    if was_training:
        model.train()
    return total_loss / max(1, n_batches)


@torch.inference_mode()
def run_smoke_sanity_check(model: DeepThinNMT, dataset: Dataset, device: torch.device, n_eval: int = 8) -> None:
    was_training = model.training
    model.eval()
    total_tok, correct_tok, exact_cnt = 0, 0, 0
    k = min(n_eval, len(dataset))
    for idx in range(k):
        src_i, tgt_i = dataset[idx]
        src_t = torch.tensor([src_i], device=device, dtype=torch.long)
        pred, _, _ = model.translate_greedy(src_t, max_new_tokens=len(tgt_i) + 4)
        if pred == tgt_i:
            exact_cnt += 1
        correct_tok += sum(1 for a, b in zip(pred, tgt_i) if a == b)
        total_tok += len(tgt_i)
    if was_training:
        model.train()
    print(
        f"  [Sanity Check ({k} samples)] Exact match: {exact_cnt}/{k} | "
        f"Token acc: {correct_tok / max(1, total_tok) * 100:.1f}%"
    )


# ---------------------------------------------------------------------------
# 4. Main Training Loop & CLI
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_amp(device: torch.device, args: argparse.Namespace) -> Tuple[bool, torch.dtype, bool]:
    """Returns `(amp_enabled, amp_dtype, use_grad_scaler)`."""
    if args.no_amp:
        return False, torch.float32, False
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if device.type == "cpu" and args.bf16:
        return True, torch.bfloat16, False
    return False, torch.float32, False


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pan Lightweight NMT Trainer (SSRU / CTC / CTC-Refine + QAT)")
    # Mode & data
    p.add_argument("--mode", choices=["smoke", "train"], default="smoke")
    p.add_argument("--train_data", type=str, default=None, help="Path to parallel TSV or JSONL file (--mode train)")
    p.add_argument("--valid_data", type=str, default=None, help="Optional validation TSV or JSONL file")
    p.add_argument("--src_key", type=str, default="src", help="JSONL source field name")
    p.add_argument("--tgt_key", type=str, default="tgt", help="JSONL target field name")
    p.add_argument("--spm_model", type=str, default=None, help="Optional SentencePiece .model path")
    p.add_argument("--smoke_samples", type=int, default=1024)
    p.add_argument("--smoke_vocab", type=int, default=128)

    # Architecture
    p.add_argument("--decoder", choices=list(VALID_DECODER_TYPES), default="ssru")
    p.add_argument("--vocab_size", type=int, default=16384, help="Vocab size (overridden by tokenizer in train mode)")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--enc_layers", type=int, default=10)
    p.add_argument("--dec_layers", type=int, default=1)
    p.add_argument("--share_enc_layers", action="store_true", help="Share weights every 2 encoder layers")
    p.add_argument("--ctc_upsample", type=int, default=2)
    p.add_argument("--ctc_refine_layers", type=int, default=1)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.05)

    # Optimization
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=0, help="Stop after N optimizer steps (0 = full epochs)")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=20)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--refine_loss_weight", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=1.0)

    # EMA, QAT, AMP & Checkpoints
    p.add_argument("--ema", action="store_true", help="Enable EMA weights (default decay=0.999)")
    p.add_argument("--ema_decay", type=float, default=0.0, help="Explicit EMA decay (>0 enables EMA)")
    p.add_argument("--qat", action="store_true", help="Enable per-channel INT8 fake-quantization QAT")
    p.add_argument("--bf16", action="store_true", help="Enable CPU BF16 autocast")
    p.add_argument("--no_amp", action="store_true", help="Disable AMP and force FP32")
    p.add_argument("--save_dir", type=str, default=None, help="Directory to save checkpoints (latest.pt / best.pt)")
    p.add_argument("--save_every", type=int, default=0, help="Save periodic checkpoint every N optimizer steps")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    p.add_argument("--log_every", type=int, default=20, help="Log step metrics every N optimizer steps")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = configure_amp(device, args)
    print(
        f"[Env] Device: {device} | PyTorch: {torch.__version__} | CPUs: {os.cpu_count()} | "
        f"AMP: {amp_enabled} ({amp_dtype})"
    )

    # 1. Load checkpoint metadata early if resuming
    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        print(f"[Resume] Loaded checkpoint from {args.resume} (step={resume_ckpt.get('step', 0)}, epoch={resume_ckpt.get('epoch', 0)})")

    # 2. Build dataset & tokenizer
    pad_id, bos_id, eos_id, unk_id = 0, 1, 2, 3
    if args.mode == "smoke":
        vocab_size = args.smoke_vocab
        train_ds: Dataset = SyntheticReorderDataset(
            n_samples=args.smoke_samples,
            vocab_size=vocab_size,
            min_len=8,
            max_len=16,
            seed=args.seed,
        )
        valid_ds: Optional[Dataset] = None
    else:
        if not args.train_data:
            raise ValueError("--train_data is required when --mode train")
        tokenizer = build_tokenizer(args.spm_model)
        vocab_size = tokenizer.vocab_size
        pad_id, bos_id, eos_id, unk_id = tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id, tokenizer.unk_id
        ctc_up_filter = args.ctc_upsample if args.decoder in ("ctc", "ctc_refine") else None
        train_ds = ParallelTextDataset(
            args.train_data,
            tokenizer=tokenizer,
            max_len=args.max_len,
            src_key=args.src_key,
            tgt_key=args.tgt_key,
            ctc_upsample=ctc_up_filter,
        )
        valid_ds = None
        if args.valid_data:
            valid_ds = ParallelTextDataset(
                args.valid_data,
                tokenizer=tokenizer,
                max_len=args.max_len,
                src_key=args.src_key,
                tgt_key=args.tgt_key,
                ctc_upsample=ctc_up_filter,
            )

    # 3. Build model config & model
    if resume_ckpt is not None and "config" in resume_ckpt:
        cfg = NMTConfig.from_dict(resume_ckpt["config"])
    else:
        cfg = NMTConfig(
            vocab_size=vocab_size,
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
            dropout=args.dropout,
            pad_id=pad_id,
            bos_id=bos_id,
            eos_id=eos_id,
            unk_id=unk_id,
        )

    model = DeepThinNMT(cfg)
    if args.qat or (resume_ckpt is not None and resume_ckpt.get("qat_enabled", False)):
        n_qat = model.enable_qat(True)
        print(f"[QAT] Enabled per-channel INT8 fake quantization on {n_qat} Linear layers.")

    size_info = estimate_model_size(model)
    print(
        f"[Model] decoder={cfg.decoder_type} | enc={cfg.enc_layers}L (share={cfg.share_enc_layers}) | "
        f"dec={cfg.dec_layers}L | d={cfg.d_model} | ff={cfg.d_ff} | vocab={cfg.vocab_size}\n"
        f"        Unique Params: {size_info['unique_params']:,} ({size_info['unique_params']/1e6:.2f}M) | "
        f"FP32: {size_info['fp32_mb']:.2f} MB | Est. INT8: {size_info['int8_mb']:.2f} MB"
    )

    model.to(device)

    # 4. DataLoaders with LengthBucketSampler
    train_lengths = [len(train_ds[i][0]) + len(train_ds[i][1]) for i in range(len(train_ds))]
    train_sampler = LengthBucketSampler(train_lengths, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    collate_fn = lambda b: collate_nmt(b, cfg.pad_id, cfg.bos_id, cfg.eos_id)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    valid_loader = None
    if valid_ds is not None:
        valid_lengths = [len(valid_ds[i][0]) + len(valid_ds[i][1]) for i in range(len(valid_ds))]
        valid_sampler = LengthBucketSampler(valid_lengths, batch_size=args.batch_size, shuffle=False, seed=args.seed)
        valid_loader = DataLoader(
            valid_ds,
            batch_sampler=valid_sampler,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    # 5. Optimizer, Scheduler, Scaler, EMA
    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_steps=args.warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    ema_decay = args.ema_decay if args.ema_decay > 0.0 else (0.999 if args.ema else 0.0)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    if ema is not None:
        print(f"[EMA] Enabled with decay={ema_decay}")

    # 6. Restore states if resuming
    global_step = 0
    start_epoch = 1
    best_loss = float("inf")
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if ema is not None and resume_ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(resume_ckpt["ema_state_dict"], device=device)
        global_step = int(resume_ckpt.get("step", 0))
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_loss = float(resume_ckpt.get("best_loss", float("inf")))
        # Ensure we still run if user increased epochs or max_steps
        if start_epoch > args.epochs and args.max_steps == 0:
            args.epochs = start_epoch
        print(f"[Resume] Restored state: starting at epoch={start_epoch}, global_step={global_step}, best_loss={best_loss:.4f}")

    # 7. Training Loop
    ctc_loss_fn = nn.CTCLoss(blank=cfg.pad_id, zero_infinity=True)
    save_dir = Path(args.save_dir) if args.save_dir else None
    grad_accum = max(1, args.grad_accum)
    t_start = time.perf_counter()

    model.train()
    stop_training = False
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_loss = 0.0
        epoch_step1_loss = 0.0
        epoch_step2_loss = 0.0
        n_micro = 0
        optimizer.zero_grad(set_to_none=True)

        for micro_idx, batch in enumerate(train_loader, start=1):
            loss, metrics = compute_batch_loss(
                model=model,
                batch=batch,
                device=device,
                ctc_loss_fn=ctc_loss_fn,
                label_smoothing=args.label_smoothing,
                refine_loss_weight=args.refine_loss_weight,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch={epoch}, step={global_step}: {loss.item()}")

            scaled_loss = loss / grad_accum
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            epoch_loss += metrics["loss"]
            if "loss_step1" in metrics:
                epoch_step1_loss += metrics["loss_step1"]
                epoch_step2_loss += metrics["loss_step2"]
            n_micro += 1

            is_step_boundary = (micro_idx % grad_accum == 0) or (micro_idx == len(train_loader))
            if is_step_boundary:
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)
                global_step += 1

                if args.log_every > 0 and global_step % args.log_every == 0:
                    lr_now = scheduler.get_last_lr()[0]
                    extra = ""
                    if "loss_step1" in metrics:
                        extra = f" | l1: {metrics['loss_step1']:.4f} | l2: {metrics['loss_step2']:.4f}"
                    print(
                        f"    step {global_step:05d} | lr: {lr_now:.2e} | loss: {metrics['loss']:.4f}{extra} | "
                        f"elapsed: {time.perf_counter() - t_start:.1f}s"
                    )

                if save_dir is not None and args.save_every > 0 and global_step % args.save_every == 0:
                    save_checkpoint(
                        save_dir / f"step_{global_step:06d}.pt",
                        model, optimizer, scheduler, ema, global_step, epoch, best_loss, args
                    )

                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop_training = True
                    break

        avg_train_loss = epoch_loss / max(1, n_micro)
        eval_metric = avg_train_loss
        val_str = ""
        if valid_loader is not None:
            if ema is not None:
                ema.apply_shadow(model)
            val_loss = evaluate_loader(
                model, valid_loader, device, ctc_loss_fn, args.label_smoothing,
                args.refine_loss_weight, amp_enabled, amp_dtype,
            )
            if ema is not None:
                ema.restore(model)
            eval_metric = val_loss
            val_str = f" | val_loss: {val_loss:.4f}"

        refine_str = ""
        if cfg.decoder_type == "ctc_refine" and n_micro > 0:
            refine_str = f" (l1={epoch_step1_loss/n_micro:.4f}, l2={epoch_step2_loss/n_micro:.4f})"

        elapsed = time.perf_counter() - t_start
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"  Epoch {epoch:02d} | step {global_step:05d} | lr: {lr_now:.2e} | "
            f"loss: {avg_train_loss:.4f}{refine_str}{val_str} | elapsed: {elapsed:.1f}s"
        )

        if save_dir is not None:
            if eval_metric < best_loss:
                best_loss = eval_metric
                if ema is not None:
                    ema.apply_shadow(model)
                save_checkpoint(
                    save_dir / "best.pt", model, optimizer, scheduler, ema, global_step, epoch, best_loss, args
                )
                if ema is not None:
                    ema.restore(model)
            save_checkpoint(
                save_dir / "latest.pt", model, optimizer, scheduler, ema, global_step, epoch, best_loss, args
            )

        if stop_training:
            break

    if args.mode == "smoke":
        if ema is not None:
            ema.apply_shadow(model)
        run_smoke_sanity_check(model, train_ds, device, n_eval=8)
        if ema is not None:
            ema.restore(model)


if __name__ == "__main__":
    main()
