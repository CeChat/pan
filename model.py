#!/usr/bin/env python3
"""
Pan Lightweight NMT Core Model Architecture (`model.py`)

Target profile: 10-20 MB INT8 footprint, >1,000 tok/s batch=1 on 4-core CPU.

Features:
  - Deep & Thin Encoder: Pre-RMSNorm + RoPE + SwiGLU + DeepNorm residual scaling.
  - Optional cross-layer weight sharing (`share_enc_layers=True`: every 2 encoder layers share weights).
  - Three switchable decoders:
      * `ssru`       : 1-2L SSRU + Cross-Attention (inference supports cached Encoder K/V + lexical shortlist).
      * `ctc`        : 1-step parallel CTC decoder (linear upsampling + lightweight bidirectional layers).
      * `ctc_refine` : 2-step iterative refinement decoder (Step 1 CTC draft embedding feedback + Step 2
                       lightweight bidirectional refinement layers; joint CTC + Refine CTC training).
  - Built-in lightweight QAT (per-channel symmetric INT8 weight fake-quantization with STE via `enable_qat()`).
  - Tied-embedding safe initialization (`std=0.02`, `pad_id` zeroed).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Lightweight Per-Channel INT8 QAT (Fake Quantization with STE)
# ---------------------------------------------------------------------------

def fake_quant_per_channel_int8(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Symmetric per-output-channel INT8 weight fake quantization with Straight-Through Estimator (STE).
    Quantization grid: [-127, 127] per row (dim=0).
    """
    reduce_dims = tuple(range(1, weight.ndim))
    max_abs = weight.detach().abs().amax(dim=reduce_dims, keepdim=True)
    scale = (max_abs / 127.0).clamp(min=eps)
    w_q = torch.clamp(torch.round(weight / scale), -127.0, 127.0) * scale
    return weight + (w_q - weight).detach()


class QATLinear(nn.Linear):
    """
    Drop-in subclass of `nn.Linear` that preserves exact `state_dict` keys (`weight`, `bias`)
    and Parameter identity (crucial for tied embeddings), while applying per-channel INT8
    fake quantization on weights when `qat_enabled` is True.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qat_enabled: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.qat_enabled = qat_enabled

    @classmethod
    def from_linear(cls, linear: nn.Linear, qat_enabled: bool = True) -> "QATLinear":
        qat_mod = cls.__new__(cls)
        nn.Module.__init__(qat_mod)
        qat_mod.in_features = linear.in_features
        qat_mod.out_features = linear.out_features
        # Preserve exact Parameter object references (keeps tied weights intact)
        qat_mod.weight = linear.weight
        qat_mod.bias = linear.bias
        qat_mod.qat_enabled = qat_enabled
        return qat_mod

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w = fake_quant_per_channel_int8(self.weight) if self.qat_enabled else self.weight
        return F.linear(input, w, self.bias)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, qat_enabled={self.qat_enabled}"


def set_module_qat(module: nn.Module, enabled: bool = True) -> int:
    """
    Recursively wrap `nn.Linear` submodules with `QATLinear` (if not already wrapped)
    and toggle `qat_enabled`. Returns the number of affected linear layers.
    """
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QATLinear):
            child.qat_enabled = enabled
            count += 1
        elif isinstance(child, nn.Linear):
            setattr(module, name, QATLinear.from_linear(child, qat_enabled=enabled))
            count += 1
        else:
            count += set_module_qat(child, enabled=enabled)
    return count


# ---------------------------------------------------------------------------
# 2. Core Modern Lightweight Building Blocks (RMSNorm, RoPE, SwiGLU, MHA, SSRU)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [>=T, D/2]
    t = x.size(2)
    c = cos[:t].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    s = sin[:t].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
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
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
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
            q,
            k,
            v,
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
    """Pre-RMSNorm + RoPE Multi-Head Attention + SwiGLU FFN with DeepNorm residual scaling."""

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
    Replaces decoder masked self-attention with fast elementwise recurrence:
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
# 3. Configuration & Full Model (`NMTConfig`, `DeepThinNMT`)
# ---------------------------------------------------------------------------

VALID_DECODER_TYPES = ("ssru", "ctc", "ctc_refine")


@dataclass
class NMTConfig:
    vocab_size: int = 16384
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 512
    enc_layers: int = 10
    dec_layers: int = 1
    decoder_type: str = "ssru"  # "ssru" | "ctc" | "ctc_refine"
    share_enc_layers: bool = False  # Share weights every 2 encoder layers
    ctc_upsample: int = 2
    ctc_refine_layers: int = 1  # Step-2 refinement bidirectional layer count for "ctc_refine"
    max_len: int = 256
    dropout: float = 0.05
    pad_id: int = 0  # Also CTC blank_id for "ctc" / "ctc_refine"
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        if self.decoder_type not in VALID_DECODER_TYPES:
            raise ValueError(f"Unknown decoder_type '{self.decoder_type}', expected one of {VALID_DECODER_TYPES}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.enc_layers < 1 or self.dec_layers < 1:
            raise ValueError("enc_layers and dec_layers must be >= 1")
        if self.ctc_upsample < 1:
            raise ValueError("ctc_upsample must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NMTConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class DeepThinNMT(nn.Module):
    def __init__(self, cfg: NMTConfig):
        super().__init__()
        self.cfg = cfg
        self.qat_enabled = False

        # Tied-embedding safe initialization (keeps initial logits O(1))
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed.weight[cfg.pad_id].zero_()

        # DeepNorm-style residual scaling for stable deep-thin encoder training
        res_scale = 1.0 / math.sqrt(2.0 * cfg.enc_layers)
        num_unique_enc = (cfg.enc_layers + 1) // 2 if cfg.share_enc_layers else cfg.enc_layers
        self.encoder_layers = nn.ModuleList([
            ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=res_scale, dropout=cfg.dropout)
            for _ in range(num_unique_enc)
        ])
        self.enc_norm = RMSNorm(cfg.d_model)

        # Switchable Decoder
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
        elif cfg.decoder_type == "ctc_refine":
            # Step 1: Upsample + lightweight bidirectional CTC draft
            self.ctc_upsample_proj = nn.Linear(cfg.d_model, cfg.d_model * cfg.ctc_upsample, bias=False)
            self.ctc_layers = nn.ModuleList([
                ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=1.0, dropout=cfg.dropout)
                for _ in range(cfg.dec_layers)
            ])
            # Step 2: Feedback Step 1 draft embeddings + lightweight bidirectional refinement
            self.refine_fuse = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
            self.refine_layers = nn.ModuleList([
                ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=1.0, dropout=cfg.dropout)
                for _ in range(cfg.ctc_refine_layers)
            ])
            self.refine_norm = RMSNorm(cfg.d_model)
        else:
            raise ValueError(f"Unknown decoder_type: {cfg.decoder_type}")

        self.dec_norm = RMSNorm(cfg.d_model)

        # Tied output projection (tied-embeddings-all)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        # RoPE cache sized for upsampled sequences
        rope_len = cfg.max_len * max(1, cfg.ctc_upsample)
        cos, sin = precompute_rope_cache(rope_len, cfg.d_model // cfg.n_heads, base=cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def enable_qat(self, enabled: bool = True) -> int:
        """Enable or disable per-channel INT8 fake quantization (STE) on all Linear layers."""
        n_layers = set_module_qat(self, enabled=enabled)
        # Re-verify tied embedding pointer remains intact
        assert self.lm_head.weight is self.embed.weight, "Weight tying broken after QAT wrapping!"
        self.qat_enabled = enabled
        return n_layers

    def _get_rope(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.rope_cos.size(0):
            cos, sin = precompute_rope_cache(
                seq_len,
                self.cfg.d_model // self.cfg.n_heads,
                base=self.cfg.rope_base,
                device=device,
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos, self.rope_sin

    def encode(self, src_ids: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed(src_ids)
        rope = self._get_rope(src_ids.size(1), src_ids.device)
        if self.cfg.share_enc_layers:
            for layer_idx in range(self.cfg.enc_layers):
                layer = self.encoder_layers[layer_idx // 2]
                x = layer(x, src_mask=src_mask, rope=rope)
        else:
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

    def _ctc_step1(
        self,
        enc_out: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        b, t, d = enc_out.shape
        up = self.ctc_upsample_proj(enc_out).view(b, t * self.cfg.ctc_upsample, d)
        up_mask = None
        if src_mask is not None:
            up_mask = src_mask.repeat_interleave(self.cfg.ctc_upsample, dim=1)
        rope = self._get_rope(up.size(1), up.device)
        for layer in self.ctc_layers:
            up = layer(up, src_mask=up_mask, rope=rope)
        h1 = self.dec_norm(up)
        logits1 = self.lm_head(h1)
        return h1, logits1, up_mask

    def forward_ctc(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        enc_out = self.encode(src_ids, src_mask=src_mask)
        _, logits1, _ = self._ctc_step1(enc_out, src_mask=src_mask)
        return logits1

    def forward_ctc_refine(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        2-step parallel CTC refinement forward pass.
        Returns `(logits_step1, logits_step2)` for joint CTC + Refine CTC optimization.
        """
        enc_out = self.encode(src_ids, src_mask=src_mask)
        h1, logits1, up_mask = self._ctc_step1(enc_out, src_mask=src_mask)

        # Step 1 discrete draft feedback into Step 2 refinement
        draft_ids = logits1.detach().argmax(dim=-1)
        draft_emb = self.embed(draft_ids)
        h2 = self.refine_fuse(torch.cat([h1, draft_emb], dim=-1))

        rope = self._get_rope(h2.size(1), h2.device)
        for layer in self.refine_layers:
            h2 = layer(h2, src_mask=up_mask, rope=rope)
        logits2 = self.lm_head(self.refine_norm(h2))
        return logits1, logits2

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ):
        if self.cfg.decoder_type == "ssru":
            if tgt_in_ids is None:
                raise ValueError("tgt_in_ids is required when decoder_type == 'ssru'")
            return self.forward_ssru(src_ids, tgt_in_ids, src_mask=src_mask)
        if self.cfg.decoder_type == "ctc":
            return self.forward_ctc(src_ids, src_mask=src_mask)
        if self.cfg.decoder_type == "ctc_refine":
            return self.forward_ctc_refine(src_ids, src_mask=src_mask)
        raise ValueError(f"Unsupported decoder_type: {self.cfg.decoder_type}")

    @staticmethod
    def ctc_collapse(raw_ids: List[int], blank_id: int = 0) -> List[int]:
        collapsed: List[int] = []
        prev = -1
        for tok in raw_ids:
            if tok != prev and tok != blank_id:
                collapsed.append(tok)
            prev = tok
        return collapsed

    @torch.inference_mode()
    def translate_ssru_greedy(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 64,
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
            shortlist_w = self.embed.weight.index_select(0, shortlist_ids)
            if self.qat_enabled:
                shortlist_w = fake_quant_per_channel_int8(shortlist_w)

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
        _, logits, _ = self._ctc_step1(enc_out, src_mask=None)
        raw_ids = logits.argmax(dim=-1)[0].tolist()
        collapsed = self.ctc_collapse(raw_ids, blank_id=self.cfg.pad_id)
        t_dec = time.perf_counter() - t1
        return collapsed, t_enc, t_dec

    @torch.inference_mode()
    def translate_ctc_refine_greedy(self, src_ids: torch.Tensor) -> Tuple[List[int], float, float]:
        """Batch=1 2-step parallel CTC + refinement decoding."""
        t0 = time.perf_counter()
        enc_out = self.encode(src_ids, src_mask=None)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        h1, logits1, _ = self._ctc_step1(enc_out, src_mask=None)
        draft_ids = logits1.argmax(dim=-1)
        draft_emb = self.embed(draft_ids)
        h2 = self.refine_fuse(torch.cat([h1, draft_emb], dim=-1))
        rope = self._get_rope(h2.size(1), h2.device)
        for layer in self.refine_layers:
            h2 = layer(h2, src_mask=None, rope=rope)
        logits2 = self.lm_head(self.refine_norm(h2))
        raw_ids = logits2.argmax(dim=-1)[0].tolist()
        collapsed = self.ctc_collapse(raw_ids, blank_id=self.cfg.pad_id)
        t_dec = time.perf_counter() - t1
        return collapsed, t_enc, t_dec

    @torch.inference_mode()
    def translate_greedy(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 64,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], float, float]:
        if self.cfg.decoder_type == "ssru":
            return self.translate_ssru_greedy(src_ids, max_new_tokens=max_new_tokens, shortlist_ids=shortlist_ids)
        if self.cfg.decoder_type == "ctc":
            return self.translate_ctc_greedy(src_ids)
        if self.cfg.decoder_type == "ctc_refine":
            return self.translate_ctc_refine_greedy(src_ids)
        raise ValueError(f"Unsupported decoder_type: {self.cfg.decoder_type}")


# ---------------------------------------------------------------------------
# 4. Parameter Accounting & Footprint Utilities
# ---------------------------------------------------------------------------

def count_unique_parameters(model: nn.Module) -> int:
    """Count unique parameters (deduplicated by object id for tied/shared weights)."""
    return sum({id(p): p.numel() for p in model.parameters()}.values())


def estimate_model_size(model: nn.Module) -> Dict[str, float]:
    n_params = count_unique_parameters(model)
    return {
        "unique_params": n_params,
        "fp32_mb": n_params * 4.0 / (1024 ** 2),
        "fp16_mb": n_params * 2.0 / (1024 ** 2),
        "int8_mb": n_params * 1.0 / (1024 ** 2),
    }
