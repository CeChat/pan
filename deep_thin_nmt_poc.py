#!/usr/bin/env python3
"""
Deep & Thin Encoder NMT PoC (Switchable 1L-SSRU Autoregressive vs 1-Step CTC Parallel Decoder)

Designed for:
  1. Fast CPU smoke-testing & architecture verification (local / sandbox).
  2. Single-command Colab GPU training: `colab run --gpu T4 deep_thin_nmt_poc.py -- --mode both ...`
  3. Dynamic INT8 quantization & batch=1 CPU latency/throughput benchmarking (Encoder vs Decoder breakdown).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler, DataLoader


# ---------------------------------------------------------------------------
# 1. Core Modern Lightweight Building Blocks (RMSNorm, RoPE, SwiGLU, SSRU)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def precompute_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    t = x.size(2)
    c = cos[:t].unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    s = sin[:t].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_rope: bool = True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, t_q, d = q_in.shape
        q = self.q_proj(q_in).view(b, t_q, self.n_heads, self.head_dim).transpose(1, 2)

        if cached_kv is not None:
            k, v = cached_kv
        else:
            src = q_in if kv_in is None else kv_in
            t_k = src.size(1)
            k = self.k_proj(src).view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(src).view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
            if self.use_rope and rope is not None:
                cos, sin = rope
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T_k]

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, t_q, d)
        return self.o_proj(out)

    def project_kv(self, kv_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t_k, _ = kv_in.shape
        k = self.k_proj(kv_in).view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        return k, v


class ThinEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, res_scale: float = 1.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=True)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)
        self.res_scale = res_scale

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor],
        rope: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.res_scale * self.attn(self.norm1(x), key_padding_mask=src_mask, rope=rope)
        x = x + self.res_scale * self.ffn(self.norm2(x))
        return x


class SSRU(nn.Module):
    """
    Simpler Simple Recurrent Unit (Bergamot / Marian style).
    Replaces decoder masked self-attention with a fast elementwise recurrence:
      f_t = sigmoid(W_f x_t + b_f)
      c_t = f_t * c_{t-1} + (1 - f_t) * (W_u x_t)
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model * 2, bias=True)
        nn.init.constant_(self.proj.bias[d_model:], 1.0)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        u, f_logits = self.proj(x).chunk(2, dim=-1)
        f = torch.sigmoid(f_logits)

        c = torch.zeros(b, d, device=x.device, dtype=x.dtype) if state is None else state

        if t == 1:
            c = f[:, 0] * c + (1.0 - f[:, 0]) * u[:, 0]
            return c.unsqueeze(1), c

        outs = []
        for step in range(t):
            c = f[:, step] * c + (1.0 - f[:, step]) * u[:, step]
            outs.append(c)
        return torch.stack(outs, dim=1), c


class SSRUDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.ssru = SSRU(d_model)
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=False)
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        ssru_state: Optional[torch.Tensor] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r, new_state = self.ssru(self.norm1(x), state=ssru_state)
        x = x + r
        x = x + self.cross_attn(self.norm2(x), kv_in=enc_out, key_padding_mask=src_mask, cached_kv=cached_kv)
        x = x + self.ffn(self.norm3(x))
        return x, new_state


# ---------------------------------------------------------------------------
# 2. Full Model: Deep & Thin Encoder + Switchable (SSRU AR vs 1-Step CTC)
# ---------------------------------------------------------------------------

@dataclass
class NMTConfig:
    vocab_size: int = 16384
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 512
    enc_layers: int = 10
    dec_layers: int = 1
    decoder_type: str = "ssru"  # "ssru" or "ctc"
    ctc_upsample: int = 2
    max_len: int = 256
    dropout: float = 0.05
    pad_id: int = 0  # Also CTC blank_id when decoder_type == "ctc"
    bos_id: int = 1
    eos_id: int = 2


class DeepThinNMT(nn.Module):
    def __init__(self, cfg: NMTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        # Tied-embedding safe initialization (keeps initial logits O(1))
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed.weight[cfg.pad_id].zero_()

        # DeepNorm-style residual scaling for stable deep-thin encoder training
        res_scale = 1.0 / math.sqrt(2.0 * cfg.enc_layers)
        self.encoder_layers = nn.ModuleList([
            ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=res_scale, dropout=cfg.dropout)
            for _ in range(cfg.enc_layers)
        ])
        self.enc_norm = RMSNorm(cfg.d_model)

        if cfg.decoder_type == "ssru":
            self.decoder_layers = nn.ModuleList([
                SSRUDecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)
                for _ in range(cfg.dec_layers)
            ])
        elif cfg.decoder_type == "ctc":
            self.ctc_upsample_proj = nn.Linear(cfg.d_model, cfg.d_model * cfg.ctc_upsample, bias=False)
            self.ctc_layers = nn.ModuleList([
                ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=1.0, dropout=cfg.dropout)
                for _ in range(cfg.dec_layers)
            ])
        else:
            raise ValueError(f"Unknown decoder_type: {cfg.decoder_type}")

        self.dec_norm = RMSNorm(cfg.d_model)
        # Tied output projection (tied-embeddings-all)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        cos, sin = precompute_rope_cache(cfg.max_len * max(1, cfg.ctc_upsample), cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def encode(self, src_ids: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed(src_ids)
        rope = (self.rope_cos, self.rope_sin)
        for layer in self.encoder_layers:
            x = layer(x, src_mask=src_mask, rope=rope)
        return self.enc_norm(x)

    def forward_ssru(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        enc_out = self.encode(src_ids, src_mask=src_mask)
        x = self.embed(tgt_in_ids)
        for layer in self.decoder_layers:
            x, _ = layer(x, enc_out, src_mask=src_mask)
        return self.lm_head(self.dec_norm(x))

    def forward_ctc(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        enc_out = self.encode(src_ids, src_mask=src_mask)
        b, t, d = enc_out.shape
        up = self.ctc_upsample_proj(enc_out).view(b, t * self.cfg.ctc_upsample, d)
        up_mask = None
        if src_mask is not None:
            up_mask = src_mask.repeat_interleave(self.cfg.ctc_upsample, dim=1)
        rope = (self.rope_cos, self.rope_sin)
        for layer in self.ctc_layers:
            up = layer(up, src_mask=up_mask, rope=rope)
        return self.lm_head(self.dec_norm(up))

    @torch.inference_mode()
    def translate_ssru_greedy(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 32,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], float, float]:
        """Batch=1 fast greedy decoding with cached encoder K/V and optional lexical shortlist."""
        t0 = time.perf_counter()
        enc_out = self.encode(src_ids, src_mask=None)
        cached_kvs = [layer.cross_attn.project_kv(enc_out) for layer in self.decoder_layers]
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        states: List[Optional[torch.Tensor]] = [None] * len(self.decoder_layers)
        cur = torch.tensor([[self.cfg.bos_id]], device=src_ids.device, dtype=torch.long)
        out_tokens: List[int] = []

        shortlist_w = None
        if shortlist_ids is not None:
            shortlist_w = self.embed.weight.index_select(0, shortlist_ids)  # [K, D]

        for _ in range(max_new_tokens):
            x = self.embed(cur)
            for i, layer in enumerate(self.decoder_layers):
                x, states[i] = layer(x, enc_out, src_mask=None, ssru_state=states[i], cached_kv=cached_kvs[i])
            h = self.dec_norm(x)[:, 0]  # [1, D]
            if shortlist_w is not None and shortlist_ids is not None:
                logits = F.linear(h, shortlist_w)
                next_id = int(shortlist_ids[logits.argmax(dim=-1).item()].item())
            else:
                logits = self.lm_head(h)
                next_id = int(logits.argmax(dim=-1).item())
            if next_id == self.cfg.eos_id:
                break
            out_tokens.append(next_id)
            cur[0, 0] = next_id

        t_dec = time.perf_counter() - t1
        return out_tokens, t_enc, t_dec

    @torch.inference_mode()
    def translate_ctc_greedy(self, src_ids: torch.Tensor) -> Tuple[List[int], float, float]:
        """Batch=1 1-step parallel CTC decoding."""
        t0 = time.perf_counter()
        enc_out = self.encode(src_ids, src_mask=None)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        b, t, d = enc_out.shape
        up = self.ctc_upsample_proj(enc_out).view(b, t * self.cfg.ctc_upsample, d)
        rope = (self.rope_cos, self.rope_sin)
        for layer in self.ctc_layers:
            up = layer(up, src_mask=None, rope=rope)
        logits = self.lm_head(self.dec_norm(up))  # [1, T*up, V]
        raw_ids = logits.argmax(dim=-1)[0].tolist()

        collapsed: List[int] = []
        prev = -1
        for tok in raw_ids:
            if tok != prev and tok != self.cfg.pad_id:
                collapsed.append(tok)
            prev = tok
        t_dec = time.perf_counter() - t1
        return collapsed, t_enc, t_dec


# ---------------------------------------------------------------------------
# 3. Synthetic Reordering Dataset (Smoke Test) & Length Bucketing Sampler
# ---------------------------------------------------------------------------

class SyntheticReorderDataset(Dataset):
    """
    Pseudo-translation task requiring global phrase reordering (half-swap) + token shift,
    simulating En-Zh structural reordering so we can verify both SSRU and CTC
    genuinely converge on CPU in seconds.
    """

    def __init__(self, n_samples: int = 1024, vocab_size: int = 128, min_len: int = 8, max_len: int = 16, seed: int = 42):
        rng = random.Random(seed)
        self.pairs: List[Tuple[List[int], List[int]]] = []
        low_tok = 4
        high_tok = vocab_size - 2
        for _ in range(n_samples):
            length = rng.randint(min_len, max_len)
            src = [rng.randint(low_tok, high_tok) for _ in range(length)]
            mid = length // 2
            reordered = src[mid:] + src[:mid]
            tgt = [((tok - low_tok + 7) % (high_tok - low_tok + 1)) + low_tok for tok in reordered]
            self.pairs.append((src, tgt))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.pairs[idx]


class LengthBucketSampler(Sampler[List[int]]):
    def __init__(self, lengths: List[int], batch_size: int, shuffle: bool = True, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        batches = [indices[i:i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_nmt(batch: List[Tuple[List[int], List[int]]], pad_id: int = 0, bos_id: int = 1, eos_id: int = 2):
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
        src[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_in[i, 0] = bos_id
        tgt_in[i, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long)
        tgt_out[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        tgt_out[i, len(t)] = eos_id
        tgt_raw[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        src_lens[i] = len(s)
        tgt_lens[i] = len(t)

    src_mask = src.ne(pad_id)
    return src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens


# ---------------------------------------------------------------------------
# 4. Parameter Accounting, Training Loop & INT8 Batch=1 Latency Benchmark
# ---------------------------------------------------------------------------

def report_model_size(model: nn.Module, label: str) -> None:
    unique_params = {id(p): p.numel() for p in model.parameters()}
    total_params = sum(unique_params.values())
    fp32_mb = total_params * 4 / (1024 ** 2)
    int8_mb = total_params * 1 / (1024 ** 2)
    print(f"[{label}] Unique Params: {total_params:,} ({total_params/1e6:.2f}M) | FP32: {fp32_mb:.2f} MB | Est. INT8: {int8_mb:.2f} MB")


def run_training(model: DeepThinNMT, dataset: Dataset, args: argparse.Namespace, device: torch.device) -> None:
    model.to(device)
    model.train()
    lengths = [len(dataset[i][0]) for i in range(len(dataset))]
    sampler = LengthBucketSampler(lengths, batch_size=args.batch_size, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=lambda b: collate_nmt(b, model.cfg.pad_id, model.cfg.bos_id, model.cfg.eos_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    ctc_loss_fn = nn.CTCLoss(blank=model.cfg.pad_id, zero_infinity=True)
    use_amp = (device.type == "cuda") or (args.bf16 and device.type == "cpu")
    amp_dtype = torch.bfloat16

    step = 0
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        n_batches = 0
        for src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens in loader:
            src, src_mask = src.to(device), src_mask.to(device)
            tgt_in, tgt_out = tgt_in.to(device), tgt_out.to(device)
            tgt_raw = tgt_raw.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if model.cfg.decoder_type == "ssru":
                    logits = model.forward_ssru(src, tgt_in, src_mask=src_mask)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        tgt_out.reshape(-1),
                        ignore_index=model.cfg.pad_id,
                    )
                else:
                    logits = model.forward_ctc(src, src_mask=src_mask)
                    log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # [T_up, B, V]
                    in_lens = (src_lens * model.cfg.ctc_upsample).to(device)
                    loss = ctc_loss_fn(log_probs, tgt_raw, in_lens, tgt_lens.to(device))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1
            step += 1
            if args.max_steps > 0 and step >= args.max_steps:
                break

        avg_loss = epoch_loss / max(1, n_batches)
        elapsed = time.perf_counter() - t_start
        print(f"  Epoch {epoch:02d} | step {step:04d} | loss: {avg_loss:.4f} | elapsed: {elapsed:.1f}s")
        if args.max_steps > 0 and step >= args.max_steps:
            break

    # Quick greedy sanity check on first 8 samples
    model.eval()
    total_tok, correct_tok, exact_cnt = 0, 0, 0
    for idx in range(min(8, len(dataset))):
        src_i, tgt_i = dataset[idx]
        src_t = torch.tensor([src_i], device=device, dtype=torch.long)
        if model.cfg.decoder_type == "ssru":
            pred, _, _ = model.translate_ssru_greedy(src_t, max_new_tokens=len(tgt_i) + 4)
        else:
            pred, _, _ = model.translate_ctc_greedy(src_t)
        if pred == tgt_i:
            exact_cnt += 1
        correct_tok += sum(1 for a, b in zip(pred, tgt_i) if a == b)
        total_tok += len(tgt_i)
    print(f"  [Sanity Check (8 samples)] Exact match: {exact_cnt}/8 | Token acc: {correct_tok/max(1,total_tok)*100:.1f}%")


def benchmark_int8_cpu(model: DeepThinNMT, src_len: int = 24, out_len: int = 24, shortlist_k: int = 128, iters: int = 25, num_threads: int = 4) -> None:
    model_cpu = model.to("cpu").eval()
    torch.set_num_threads(num_threads)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_model = torch.ao.quantization.quantize_dynamic(
            model_cpu, {nn.Linear}, dtype=torch.qint8
        )

    src_ids = torch.randint(4, min(100, model.cfg.vocab_size - 1), (1, src_len), dtype=torch.long)
    sl = torch.arange(3, min(3 + shortlist_k, model.cfg.vocab_size), dtype=torch.long)

    # Warmup
    for _ in range(5):
        if model.cfg.decoder_type == "ssru":
            q_model.translate_ssru_greedy(src_ids, max_new_tokens=out_len, shortlist_ids=sl)
        else:
            q_model.translate_ctc_greedy(src_ids)

    enc_times, dec_times, gen_lens = [], [], []
    for _ in range(iters):
        if model.cfg.decoder_type == "ssru":
            toks, te, td = q_model.translate_ssru_greedy(src_ids, max_new_tokens=out_len, shortlist_ids=sl)
            gen_lens.append(len(toks))
        else:
            toks, te, td = q_model.translate_ctc_greedy(src_ids)
            gen_lens.append(max(1, out_len))
        enc_times.append(te * 1000.0)
        dec_times.append(td * 1000.0)

    avg_enc = sum(enc_times) / len(enc_times)
    avg_dec = sum(dec_times) / len(dec_times)
    total_ms = avg_enc + avg_dec
    avg_toks = sum(gen_lens) / len(gen_lens)
    tok_per_sec = avg_toks / (total_ms / 1000.0)
    print(
        f"  [INT8 CPU Benchmark | threads={num_threads} | batch=1 | src={src_len} -> out~{int(avg_toks)}]\n"
        f"    Encoder: {avg_enc:6.2f} ms | Decoder: {avg_dec:6.2f} ms | Total: {total_ms:6.2f} ms | Throughput: {tok_per_sec:7.1f} tok/s"
    )


def main():
    parser = argparse.ArgumentParser(description="Deep & Thin NMT PoC (SSRU vs 1-Step CTC)")
    parser.add_argument("--mode", choices=["smoke", "benchmark", "both"], default="both")
    parser.add_argument("--decoder", choices=["ssru", "ctc", "compare"], default="compare")
    parser.add_argument("--vocab_size", type=int, default=16384, help="Vocab size for benchmark")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--enc_layers", type=int, default=10)
    parser.add_argument("--dec_layers", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--num_threads", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--shortlist_k", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__} | Logical CPUs: {os.cpu_count()}")

    decoders = ["ssru", "ctc"] if args.decoder == "compare" else [args.decoder]

    if args.mode in ("smoke", "both"):
        print("\n=== Phase 1: Convergence Smoke Test (Synthetic Reordering Task) ===")
        smoke_vocab = 128
        ds = SyntheticReorderDataset(n_samples=1024, vocab_size=smoke_vocab, min_len=8, max_len=16)
        for dec in decoders:
            print(f"\n--- Decoder: {dec.upper()} (enc={args.enc_layers}L, dec={args.dec_layers}L, d={args.d_model}, ff={args.d_ff}) ---")
            cfg = NMTConfig(
                vocab_size=smoke_vocab,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                enc_layers=args.enc_layers,
                dec_layers=args.dec_layers,
                decoder_type=dec,
            )
            model = DeepThinNMT(cfg)
            report_model_size(model, f"Smoke-{dec}")
            run_training(model, ds, args, device)

    if args.mode in ("benchmark", "both"):
        print(f"\n=== Phase 2: Production-Scale Size & INT8 Batch=1 CPU Latency Benchmark (vocab={args.vocab_size}) ===")
        for dec in decoders:
            print(f"\n--- Decoder: {dec.upper()} (enc={args.enc_layers}L, dec={args.dec_layers}L, d={args.d_model}, ff={args.d_ff}) ---")
            cfg = NMTConfig(
                vocab_size=args.vocab_size,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                enc_layers=args.enc_layers,
                dec_layers=args.dec_layers,
                decoder_type=dec,
            )
            model = DeepThinNMT(cfg)
            report_model_size(model, f"Prod-{dec}")
            benchmark_int8_cpu(
                model,
                src_len=24,
                out_len=24,
                shortlist_k=args.shortlist_k,
                iters=25,
                num_threads=args.num_threads,
            )


if __name__ == "__main__":
    main()