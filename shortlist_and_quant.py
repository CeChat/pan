#!/usr/bin/env python3
"""
Pan Lightweight NMT — Lexical Shortlist Builder & INT8 Architecture Latency Scanner

Features:
  1. Lexical Shortlist Builder:
     - Builds per-source-token Top-K target candidate lists offline from bilingual
       parallel token sequences via co-occurrence statistics (PMI / conditional
       probability P(t|s) / Dice) plus global high-frequency fallback and
       reserved special tokens.
     - Exports compact JSON format and reports held-out token/sentence coverage
       and output-projection compression ratio.
     - Provides runtime `build_sentence_shortlist(src_ids)` directly compatible
       with `DeepThinNMT.translate_ssru_greedy(..., shortlist_ids=...)`.
  2. INT8 Quantization Exporter & Multi-Depth Batch=1 CPU Latency Scanner:
     - Dynamically imports `model.py` (if present in the repo directory) or falls
       back to `deep_thin_nmt_poc.py` (NMTConfig & DeepThinNMT interface).
     - Runs dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic`)
       across `enc_layers in {6, 8, 10, 12}` and `decoder_type in {ssru, ctc}`.
     - Outputs a clean Markdown benchmark table (Params, Est. INT8 MB, Encoder ms,
       Decoder ms, Total ms, tok/s) and optionally exports quantized checkpoints.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


DEFAULT_POC_PATH = Path(
    "/working_dir/c_2d0cecc2fe0a6b2f/artifacts/file_generation/ttl=63d/output/deep_thin_nmt_poc.py"
)


# ---------------------------------------------------------------------------
# 1. Dynamic Import Helper (model.py -> deep_thin_nmt_poc.py)
# ---------------------------------------------------------------------------

def load_nmt_module(poc_path: Optional[Path] = None) -> Tuple[Any, str]:
    """
    Import NMTConfig and DeepThinNMT from local `model.py` if present alongside
    this script, otherwise load `deep_thin_nmt_poc.py`.
    """
    script_dir = Path(__file__).resolve().parent
    candidates: List[Path] = []
    if poc_path is not None:
        candidates.append(poc_path)
    candidates.append(script_dir / "model.py")
    candidates.append(script_dir / "deep_thin_nmt_poc.py")
    candidates.append(DEFAULT_POC_PATH)

    for candidate in candidates:
        if candidate.is_file():
            module_name = f"_pan_nmt_mod_{candidate.stem}"
            spec = importlib.util.spec_from_file_location(module_name, str(candidate))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = mod
            spec.loader.exec_module(mod)
            if hasattr(mod, "NMTConfig") and hasattr(mod, "DeepThinNMT"):
                return mod, str(candidate)

    raise FileNotFoundError(
        "Could not locate a module defining `NMTConfig` and `DeepThinNMT`. "
        f"Checked: {[str(p) for p in candidates]}"
    )


# ---------------------------------------------------------------------------
# 2. Lexical Shortlist Builder & Runtime Lookup
# ---------------------------------------------------------------------------

@dataclass
class ShortlistStats:
    num_train_pairs: int
    num_eval_pairs: int
    vocab_size: int
    top_k_per_src: int
    global_top_k: int
    num_src_entries: int
    token_coverage_pct: float
    sentence_full_coverage_pct: float
    avg_sentence_shortlist_size: float
    projection_reduction_ratio: float


class LexicalShortlistBuilder:
    """
    Offline lexical shortlist builder from parallel token-ID sequences.

    Computes source-target co-occurrence statistics (optionally weighted by
    monotonic/diagonal position proximity, similar to FastAlign/IBM Model 2),
    ranks Top-K target candidates per source token, and saves compact JSON.
    """

    def __init__(
        self,
        vocab_size: int = 16384,
        top_k: int = 32,
        global_top_k: int = 64,
        special_ids: Sequence[int] = (0, 1, 2, 3),
        scoring: str = "pmi_cond",
        position_decay: float = 2.0,
    ):
        self.vocab_size = vocab_size
        self.top_k = top_k
        self.global_top_k = global_top_k
        self.special_ids = sorted(set(int(i) for i in special_ids))
        self.scoring = scoring  # "pmi_cond", "cond_prob", or "dice"
        self.position_decay = position_decay

        self.table: Dict[int, List[int]] = {}
        self.global_top_ids: List[int] = []

    def fit(self, parallel_pairs: Sequence[Tuple[Sequence[int], Sequence[int]]]) -> "LexicalShortlistBuilder":
        src_counts: Counter = Counter()
        tgt_counts: Counter = Counter()
        cooc: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        total_weight = 0.0

        for src_seq, tgt_seq in parallel_pairs:
            if not src_seq or not tgt_seq:
                continue
            len_s = len(src_seq)
            len_t = len(tgt_seq)
            for s in set(src_seq):
                src_counts[int(s)] += 1
            for t in tgt_seq:
                tgt_counts[int(t)] += 1

            # Position-aware soft alignment co-occurrence accumulation
            for i, s_tok in enumerate(src_seq):
                s_id = int(s_tok)
                pos_s = (i + 0.5) / len_s
                for j, t_tok in enumerate(tgt_seq):
                    t_id = int(t_tok)
                    pos_t = (j + 0.5) / len_t
                    w = math.exp(-self.position_decay * abs(pos_s - pos_t))
                    cooc[s_id][t_id] += w
                    total_weight += w

        # Global high-frequency target fallback (excluding special tokens)
        special_set = set(self.special_ids)
        self.global_top_ids = [
            tok for tok, _ in tgt_counts.most_common() if tok not in special_set
        ][: self.global_top_k]

        # Score and select Top-K targets for each source token
        total_tgt_tokens = max(1, sum(tgt_counts.values()))
        self.table = {}
        for s_id, tgt_weights in cooc.items():
            s_total = sum(tgt_weights.values())
            scored: List[Tuple[float, int]] = []
            for t_id, w in tgt_weights.items():
                if t_id in special_set:
                    continue
                p_t_given_s = w / max(1e-9, s_total)
                p_t = tgt_counts[t_id] / total_tgt_tokens
                if self.scoring == "cond_prob":
                    score = p_t_given_s
                elif self.scoring == "dice":
                    score = (2.0 * w) / (src_counts[s_id] + tgt_counts[t_id] + 1e-9)
                else:
                    # pmi_cond: favors both high P(t|s) and discriminative PMI
                    pmi = math.log(max(1e-9, p_t_given_s / max(1e-9, p_t)))
                    score = p_t_given_s * max(0.1, pmi + 1.0)
                scored.append((score, t_id))

            scored.sort(key=lambda x: (-x[0], x[1]))
            self.table[s_id] = [t_id for _, t_id in scored[: self.top_k]]

        return self

    def build_sentence_shortlist(
        self,
        src_ids: Sequence[int],
        max_size: Optional[int] = None,
        exclude_ids: Sequence[int] = (),
    ) -> List[int]:
        """Union of special_ids, global_top_ids, and per-source-token Top-K targets."""
        excluded = set(int(x) for x in exclude_ids)
        seen = set()
        merged: List[int] = []

        def _add(tok: int) -> None:
            if tok not in seen and tok not in excluded and 0 <= tok < self.vocab_size:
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

    def evaluate_coverage(
        self,
        eval_pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
        num_train_pairs: int = 0,
    ) -> ShortlistStats:
        total_tgt_tokens = 0
        covered_tgt_tokens = 0
        full_cov_sentences = 0
        sl_sizes: List[int] = []

        for src_seq, tgt_seq in eval_pairs:
            sl = self.build_sentence_shortlist(src_seq)
            sl_set = set(sl)
            sl_sizes.append(len(sl))
            hits = sum(1 for t in tgt_seq if int(t) in sl_set)
            total_tgt_tokens += len(tgt_seq)
            covered_tgt_tokens += hits
            if hits == len(tgt_seq):
                full_cov_sentences += 1

        avg_sl = float(np.mean(sl_sizes)) if sl_sizes else 0.0
        tok_cov = 100.0 * covered_tgt_tokens / max(1, total_tgt_tokens)
        sent_cov = 100.0 * full_cov_sentences / max(1, len(eval_pairs))
        reduction = self.vocab_size / max(1.0, avg_sl)

        return ShortlistStats(
            num_train_pairs=num_train_pairs,
            num_eval_pairs=len(eval_pairs),
            vocab_size=self.vocab_size,
            top_k_per_src=self.top_k,
            global_top_k=self.global_top_k,
            num_src_entries=len(self.table),
            token_coverage_pct=round(tok_cov, 2),
            sentence_full_coverage_pct=round(sent_cov, 2),
            avg_sentence_shortlist_size=round(avg_sl, 1),
            projection_reduction_ratio=round(reduction, 2),
        )

    def save_json(self, path: Path, stats: Optional[ShortlistStats] = None) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "vocab_size": self.vocab_size,
                "top_k": self.top_k,
                "global_top_k": self.global_top_k,
                "special_ids": self.special_ids,
                "scoring": self.scoring,
                "stats": asdict(stats) if stats is not None else None,
            },
            "global_top_ids": self.global_top_ids,
            "shortlist": {str(k): v for k, v in sorted(self.table.items())},
        }
        # Compact JSON (no redundant spaces)
        serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        path.write_text(serialized, encoding="utf-8")
        return path.stat().st_size

    @classmethod
    def load_json(cls, path: Path) -> "LexicalShortlistBuilder":
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data["meta"]
        builder = cls(
            vocab_size=int(meta["vocab_size"]),
            top_k=int(meta["top_k"]),
            global_top_k=int(meta["global_top_k"]),
            special_ids=meta["special_ids"],
            scoring=meta.get("scoring", "pmi_cond"),
        )
        builder.global_top_ids = [int(x) for x in data["global_top_ids"]]
        builder.table = {int(k): [int(t) for t in v] for k, v in data["shortlist"].items()}
        return builder


def load_parallel_token_tsv(path: Path) -> List[Tuple[List[int], List[int]]]:
    """Load space-separated integer token-ID pairs from a 2-column TSV file."""
    pairs: List[Tuple[List[int], List[int]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            src = [int(x) for x in parts[0].strip().split() if x]
            tgt = [int(x) for x in parts[1].strip().split() if x]
            if src and tgt:
                pairs.append((src, tgt))
    return pairs


def generate_synthetic_aligned_corpus(
    n_pairs: int = 3000,
    vocab_size: int = 16384,
    active_vocab: int = 2000,
    min_len: int = 10,
    max_len: int = 24,
    seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:
    """
    Generate realistic Zipfian bilingual token-ID sequences with noisy 1-to-many
    lexical translations and local phrase reordering for offline shortlist testing.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    low_id = 4
    high_id = min(vocab_size - 1, low_id + active_vocab)
    n_active = high_id - low_id

    # Zipfian token sampling probabilities
    ranks = np.arange(1, n_active + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, 1.05)
    probs /= probs.sum()

    # Deterministic 1-to-3 noisy translation lexicon
    lexicon: Dict[int, List[int]] = {}
    for s in range(low_id, high_id):
        t1 = low_id + ((s * 37 + 13) % n_active)
        t2 = low_id + ((s * 73 + 29) % n_active)
        t3 = low_id + ((s * 101 + 7) % n_active)
        lexicon[s] = [t1, t2, t3]

    pairs: List[Tuple[List[int], List[int]]] = []
    for _ in range(n_pairs):
        length = rng.randint(min_len, max_len)
        src = (low_id + np_rng.choice(n_active, size=length, p=probs)).tolist()
        tgt: List[int] = []
        for s_tok in src:
            r = rng.random()
            cands = lexicon[s_tok]
            if r < 0.72:
                tgt.append(cands[0])
            elif r < 0.90:
                tgt.append(cands[1])
            elif r < 0.97:
                tgt.append(cands[2])
            else:
                tgt.append(rng.randint(low_id, high_id - 1))
        # Mild local phrase swap to mimic bilingual reordering
        if len(tgt) >= 6:
            idx = rng.randint(1, len(tgt) - 3)
            tgt[idx], tgt[idx + 1] = tgt[idx + 1], tgt[idx]
        pairs.append((src, tgt))
    return pairs


# ---------------------------------------------------------------------------
# 3. INT8 Quantization Exporter & Multi-Depth Batch=1 CPU Latency Scanner
# ---------------------------------------------------------------------------

@dataclass
class BenchRow:
    enc_layers: int
    decoder_type: str
    unique_params: int
    est_int8_mb: float
    enc_ms: float
    dec_ms: float
    total_ms: float
    tok_per_sec: float
    avg_out_tokens: float
    exported_mb: Optional[float] = None


def count_unique_params(model: nn.Module) -> int:
    unique = {id(p): p.numel() for p in model.parameters()}
    return sum(unique.values())


def quantize_model_dynamic_int8(model: nn.Module) -> nn.Module:
    model_cpu = model.to("cpu").eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_model = torch.ao.quantization.quantize_dynamic(
            model_cpu, {nn.Linear}, dtype=torch.qint8
        )
    return q_model


def benchmark_single_config(
    nmt_mod: Any,
    enc_layers: int,
    decoder_type: str,
    vocab_size: int = 16384,
    d_model: int = 256,
    n_heads: int = 8,
    d_ff: int = 512,
    dec_layers: int = 1,
    src_len: int = 24,
    out_len: int = 24,
    shortlist_k: int = 128,
    warmup: int = 5,
    iters: int = 20,
    num_threads: int = 4,
    export_dir: Optional[Path] = None,
    seed: int = 42,
) -> BenchRow:
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)

    cfg = nmt_mod.NMTConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        decoder_type=decoder_type,
    )
    model = nmt_mod.DeepThinNMT(cfg)
    unique_params = count_unique_params(model)
    est_int8_mb = unique_params / (1024.0 ** 2)

    q_model = quantize_model_dynamic_int8(model)

    exported_mb: Optional[float] = None
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        out_path = export_dir / f"pan_enc{enc_layers}_{decoder_type}_int8.pt"
        torch.save({"config": asdict(cfg), "state_dict": q_model.state_dict()}, out_path)
        exported_mb = out_path.stat().st_size / (1024.0 ** 2)

    src_ids = torch.randint(4, min(256, vocab_size - 1), (1, src_len), dtype=torch.long)
    # Exclude eos_id=2 so untrained weights consistently run full `out_len` AR steps
    sl_ids = torch.arange(3, min(3 + shortlist_k, vocab_size), dtype=torch.long)

    for _ in range(warmup):
        if decoder_type == "ssru":
            q_model.translate_ssru_greedy(src_ids, max_new_tokens=out_len, shortlist_ids=sl_ids)
        else:
            q_model.translate_ctc_greedy(src_ids)

    enc_times: List[float] = []
    dec_times: List[float] = []
    gen_lens: List[int] = []

    for _ in range(iters):
        if decoder_type == "ssru":
            toks, te, td = q_model.translate_ssru_greedy(src_ids, max_new_tokens=out_len, shortlist_ids=sl_ids)
            gen_lens.append(max(1, len(toks)))
        else:
            toks, te, td = q_model.translate_ctc_greedy(src_ids)
            gen_lens.append(max(1, out_len))
        enc_times.append(te * 1000.0)
        dec_times.append(td * 1000.0)

    avg_enc = float(np.mean(enc_times))
    avg_dec = float(np.mean(dec_times))
    total_ms = avg_enc + avg_dec
    avg_toks = float(np.mean(gen_lens))
    tok_per_sec = avg_toks / (total_ms / 1000.0)

    return BenchRow(
        enc_layers=enc_layers,
        decoder_type=decoder_type,
        unique_params=unique_params,
        est_int8_mb=est_int8_mb,
        enc_ms=avg_enc,
        dec_ms=avg_dec,
        total_ms=total_ms,
        tok_per_sec=tok_per_sec,
        avg_out_tokens=avg_toks,
        exported_mb=exported_mb,
    )


def format_markdown_table(rows: Sequence[BenchRow]) -> str:
    headers = [
        "Enc Layers",
        "Decoder",
        "Params (M)",
        "Est. INT8 (MB)",
        "Encoder (ms)",
        "Decoder (ms)",
        "Total (ms)",
        "Throughput (tok/s)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.enc_layers} | {r.decoder_type.upper()} | {r.unique_params / 1e6:.2f} | "
            f"{r.est_int8_mb:.2f} | {r.enc_ms:.2f} | {r.dec_ms:.2f} | {r.total_ms:.2f} | {r.tok_per_sec:.1f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pan NMT Lexical Shortlist Builder & INT8 Latency Scanner")
    p.add_argument("--mode", choices=["both", "shortlist", "scan"], default="both")
    p.add_argument("--poc_path", type=Path, default=None, help="Optional path to deep_thin_nmt_poc.py or model.py")

    # Shortlist options
    p.add_argument("--parallel_tsv", type=Path, default=None, help="Space-separated token-ID parallel TSV")
    p.add_argument("--shortlist_out", type=Path, default=Path("lexical_shortlist.json"))
    p.add_argument("--shortlist_top_k", type=int, default=24, help="Top-K target tokens per source token")
    p.add_argument("--global_top_k", type=int, default=48, help="Global high-frequency fallback tokens")
    p.add_argument("--scoring", choices=["pmi_cond", "cond_prob", "dice"], default="pmi_cond")
    p.add_argument("--synth_pairs", type=int, default=3000, help="Synthetic pairs if --parallel_tsv is omitted")

    # Architecture scan options
    p.add_argument("--enc_layers", type=int, nargs="+", default=[6, 8, 10, 12])
    p.add_argument("--decoders", type=str, nargs="+", default=["ssru", "ctc"], choices=["ssru", "ctc"])
    p.add_argument("--vocab_size", type=int, default=16384)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--dec_layers", type=int, default=1)
    p.add_argument("--src_len", type=int, default=24)
    p.add_argument("--out_len", type=int, default=24)
    p.add_argument("--shortlist_k", type=int, default=128, help="Runtime shortlist size during SSRU benchmark")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--num_threads", type=int, default=min(4, os.cpu_count() or 2))
    p.add_argument("--export_dir", type=Path, default=None, help="Optional directory to save INT8 checkpoints")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.mode in ("both", "shortlist"):
        print("=== Phase 1: Lexical Shortlist Builder ===")
        if args.parallel_tsv is not None:
            all_pairs = load_parallel_token_tsv(args.parallel_tsv)
            corpus_label = str(args.parallel_tsv)
        else:
            all_pairs = generate_synthetic_aligned_corpus(
                n_pairs=args.synth_pairs,
                vocab_size=args.vocab_size,
            )
            corpus_label = f"synthetic Zipfian aligned corpus ({args.synth_pairs} pairs)"

        split_idx = max(1, int(len(all_pairs) * 0.9))
        train_pairs = all_pairs[:split_idx]
        eval_pairs = all_pairs[split_idx:] or all_pairs[-100:]

        t0 = time.perf_counter()
        builder = LexicalShortlistBuilder(
            vocab_size=args.vocab_size,
            top_k=args.shortlist_top_k,
            global_top_k=args.global_top_k,
            scoring=args.scoring,
        ).fit(train_pairs)
        stats = builder.evaluate_coverage(eval_pairs, num_train_pairs=len(train_pairs))
        json_bytes = builder.save_json(args.shortlist_out, stats=stats)
        elapsed = time.perf_counter() - t0

        print(f"Corpus               : {corpus_label}")
        print(f"Source Entries       : {stats.num_src_entries:,} (top_k={stats.top_k_per_src}, global={stats.global_top_k})")
        print(f"Held-out Token Cov   : {stats.token_coverage_pct:.2f}% | Full-Sentence Cov: {stats.sentence_full_coverage_pct:.2f}%")
        print(
            f"Avg Shortlist Size   : {stats.avg_sentence_shortlist_size:.1f} / {stats.vocab_size} "
            f"({stats.projection_reduction_ratio:.1f}x LM-head reduction)"
        )
        print(f"Exported JSON        : {args.shortlist_out} ({json_bytes / 1024.0:.1f} KB) in {elapsed:.2f}s\n")

    if args.mode in ("both", "scan"):
        nmt_mod, mod_path = load_nmt_module(args.poc_path)
        print("=== Phase 2: Dynamic INT8 Quantization & Batch=1 CPU Latency Scan ===")
        print(
            f"Model Source : {mod_path}\n"
            f"Config       : vocab={args.vocab_size}, d_model={args.d_model}, n_heads={args.n_heads}, "
            f"d_ff={args.d_ff}, dec_layers={args.dec_layers}\n"
            f"Runtime      : PyTorch {torch.__version__} | threads={args.num_threads} (logical CPUs={os.cpu_count()}) | "
            f"batch=1 | src={args.src_len} -> out={args.out_len} | SSRU shortlist_k={args.shortlist_k} | iters={args.iters}\n"
        )

        rows: List[BenchRow] = []
        for enc_l in args.enc_layers:
            for dec_t in args.decoders:
                row = benchmark_single_config(
                    nmt_mod=nmt_mod,
                    enc_layers=enc_l,
                    decoder_type=dec_t,
                    vocab_size=args.vocab_size,
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    d_ff=args.d_ff,
                    dec_layers=args.dec_layers,
                    src_len=args.src_len,
                    out_len=args.out_len,
                    shortlist_k=args.shortlist_k,
                    warmup=args.warmup,
                    iters=args.iters,
                    num_threads=args.num_threads,
                    export_dir=args.export_dir,
                )
                rows.append(row)

        print(format_markdown_table(rows))
        if args.export_dir is not None:
            print(f"\nExported INT8 checkpoints to: {args.export_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
