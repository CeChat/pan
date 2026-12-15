#!/usr/bin/env python3
"""
Pan Lightweight NMT — Source Corpus Sampling & Cleaning Tool (`prepare_corpus.py`)

Prepares clean, deduplicated, length-stratified source (or bilingual) TSV files
ready to feed directly into `distill_pipeline.py --input` or `train_spm.py --input`.

Features:
  - Multi-format input: TXT, TSV (1-col or 2-col), JSONL (supports multiple files)
    plus an optional HuggingFace `datasets` loader hook (`--hf_dataset`).
  - Cleaning pipeline:
      * Unicode NFKC normalization
      * HTML tag / script / style & entity cleanup + control character stripping
      * Whitespace collapsing & tab/newline sanitization
      * Mojibake / replacement-character & punctuation-only filtering
      * Script / language ratio filtering (`--lang en|zh|any`)
      * Character length range filtering (`--min_chars` / `--max_chars`)
      * Exact + normalized deduplication
  - Length-stratified balanced sampling across short / medium / long buckets
    (`--max_samples`, `--seed`, `--short_max`, `--medium_max`).
  - Offline `--dry_run` mode with built-in realistic corpus (short/medium/long,
    exact & normalized duplicates, HTML noise, control chars, mojibake, and
    non-target-language samples) for CPU end-to-end verification.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Data Structures & Constants
# ---------------------------------------------------------------------------

@dataclass
class RawRecord:
    src: str
    tgt: Optional[str] = None
    source_tag: str = "input"


@dataclass
class CleanRecord:
    src: str
    tgt: Optional[str] = None
    bucket: str = "medium"
    char_len: int = 0


@dataclass
class CleanConfig:
    lang: str = "en"  # "en" | "zh" | "any"
    min_chars: int = 8
    max_chars: int = 512
    min_lang_ratio: Optional[float] = None
    max_cjk_for_en: float = 0.15
    dedup_exact: bool = True
    dedup_normalized: bool = True
    short_max: int = 48
    medium_max: int = 128


_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_NORM_STRIP_RE = re.compile(r"[\W_]+", re.UNICODE)
_LATIN_CHAR_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_MOJIBAKE_RE = re.compile(r"(\ufffd|Ã[\x80-\xbf]|â€[\x90-\xbf]|ï»¿)")


# ---------------------------------------------------------------------------
# 2. Built-in Offline Dry-Run Corpus
# ---------------------------------------------------------------------------

_DRY_RUN_CORPUS: List[str] = [
    # --- Short clean English sentences (<= 48 chars) ---
    "Restart the service after editing config.",
    "INT8 quantization cuts memory usage by 4x.",
    "Save the checkpoint before exiting.",
    "Latency dropped below ten milliseconds.",
    "Enable byte fallback to avoid unknown tokens.",
    "Shared vocabularies reduce embedding size.",
    # --- Medium clean English sentences (49..128 chars) ---
    "Neural machine translation models can run directly on edge CPUs after INT8 quantization.",
    "Lexical shortlists restrict the decoder output projection to a small set of candidate tokens.",
    "Sequence-level knowledge distillation transfers the fluent output distribution of a large LLM teacher.",
    "Deep and thin encoders allocate most parameters to source representation rather than decoding.",
    "Minimum Bayes Risk decoding selects the hypothesis with the highest expected utility across candidates.",
    "Pre-RMSNorm with RoPE and SwiGLU stabilizes deep-thin encoder training on consumer GPUs.",
    # --- Long clean English sentences (> 128 chars) ---
    (
        "By combining a ten-layer deep-thin encoder with a single-layer SSRU decoder and tied 16k SentencePiece "
        "embeddings, Pan keeps its INT8 footprint under twenty megabytes while sustaining high CPU throughput."
    ),
    (
        "During offline distillation, each source sentence is translated into multiple candidate hypotheses by "
        "a strong LLM teacher, filtered by heuristic checks, and reranked using character-level chrF MBR scoring."
    ),
    (
        "Quantization-aware training applies symmetric per-channel INT8 fake quantization with straight-through "
        "estimators so that linear weights adapt smoothly before exporting the final compact edge runtime binary."
    ),
    (
        "Iterative CTC refinement feeds the discrete first-pass draft embeddings back into a lightweight "
        "bidirectional layer, closing much of the quality gap with autoregressive decoding at parallel speed."
    ),
    (
        "Stratified length sampling prevents the distillation corpus from being dominated by short UI strings "
        "or overly verbose web paragraphs, ensuring balanced exposure across short, medium, and long sequences."
    ),
    (
        "When serving batch-size-one translation requests on a four-core laptop CPU, caching encoder key-value "
        "projections and restricting the softmax to a lexical shortlist yields substantial decoding speedups."
    ),
    # --- Dirty HTML / NFKC / control-char samples (recoverable after cleaning) ---
    "<p>Edge <b>NMT</b> deployment &amp; CPU caching work seamlessly\u200b together.</p>",
    "<div><script>alert('x')</script>Ｆｕｌｌｗｉｄｔｈ　ＮＦＫＣ　normalization\x07 cleans\tnoisy\x00 text.</div>",
    # --- Exact duplicates ---
    "Restart the service after editing config.",
    "Neural machine translation models can run directly on edge CPUs after INT8 quantization.",
    # --- Normalized duplicates (case / punctuation / extra spaces) ---
    "  restart   the service after editing config!!!  ",
    "NEURAL MACHINE TRANSLATION MODELS CAN RUN DIRECTLY ON EDGE CPUS AFTER INT8 QUANTIZATION",
    # --- Too short / empty / punctuation-only ---
    "",
    "   !!! ??? ---   ",
    "OK.",
    # --- HTML-only (becomes empty after stripping tags) ---
    "<br/><div class='spacer'>&nbsp;</div>",
    # --- Mojibake / garbled text ---
    "Broken encoding sample \ufffd\ufffd\ufffd cannot be decoded properly.",
    "Garbled UTF-8 text Ã©Ã¨Ãª â€œbrokenâ€ string in crawl dump.",
    # --- Non-target language samples (filtered when --lang en) ---
    "神经机器翻译模型在经过INT8量化后可以直接在边缘CPU上运行。",
    "これは日本語のテスト文章であり、英語コーパスから除外されるべきです。",
    "Привет мир, это тестовое предложение на русском языке для проверки фильтра.",
]


# ---------------------------------------------------------------------------
# 3. Cleaning, Filtering & Bucketing Logic
# ---------------------------------------------------------------------------

def strip_control_chars(text: str) -> str:
    """Remove Unicode control/format/surrogate chars (preserving whitespace for later collapse)."""
    out: List[str] = []
    for ch in text:
        if ch in ("\t", "\n", "\r", " "):
            out.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Cs"):
            continue
        out.append(ch)
    return "".join(out)


def clean_text(text: str) -> str:
    """Apply HTML cleanup, Unicode NFKC normalization, control-char removal, and whitespace collapse."""
    s = _SCRIPT_STYLE_RE.sub(" ", text)
    s = _HTML_TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s)
    s = strip_control_chars(s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def normalized_dedup_key(text: str) -> str:
    return _NORM_STRIP_RE.sub("", text.lower())


def script_ratios(text: str) -> Tuple[float, float]:
    """Return (latin_ratio, cjk_ratio) over non-whitespace characters."""
    non_ws = [c for c in text if not c.isspace()]
    total = len(non_ws)
    if total == 0:
        return 0.0, 0.0
    joined = "".join(non_ws)
    latin = len(_LATIN_CHAR_RE.findall(joined))
    cjk = len(_CJK_CHAR_RE.findall(joined))
    return latin / total, cjk / total


def check_language(text: str, lang: str, min_lang_ratio: Optional[float], max_cjk_for_en: float) -> Tuple[bool, Optional[str]]:
    if lang == "any":
        return True, None
    latin_r, cjk_r = script_ratios(text)
    if lang == "en":
        thresh = 0.60 if min_lang_ratio is None else min_lang_ratio
        if cjk_r > max_cjk_for_en:
            return False, "lang_cjk_in_en"
        if latin_r < thresh:
            return False, "lang_low_latin_ratio"
        return True, None
    if lang == "zh":
        thresh = 0.45 if min_lang_ratio is None else min_lang_ratio
        if cjk_r < thresh:
            return False, "lang_low_cjk_ratio"
        return True, None
    return True, None


def assign_bucket(char_len: int, short_max: int, medium_max: int) -> str:
    if char_len <= short_max:
        return "short"
    if char_len <= medium_max:
        return "medium"
    return "long"


def clean_and_filter(
    records: Iterable[RawRecord],
    cfg: CleanConfig,
) -> Tuple[List[CleanRecord], Dict[str, Any]]:
    kept: List[CleanRecord] = []
    rejects: Counter = Counter()
    seen_exact: set[str] = set()
    seen_norm: set[str] = set()
    total_raw = 0

    for rec in records:
        total_raw += 1

        # Detect mojibake on raw text before NFKC/control stripping
        if _MOJIBAKE_RE.search(rec.src) or (rec.tgt is not None and _MOJIBAKE_RE.search(rec.tgt)):
            rejects["mojibake_or_garbled"] += 1
            continue

        src_clean = clean_text(rec.src)
        tgt_clean = clean_text(rec.tgt) if rec.tgt is not None else None

        if not src_clean or _PUNCT_ONLY_RE.match(src_clean):
            rejects["empty_or_punct_only"] += 1
            continue

        if tgt_clean is not None and (not tgt_clean or _PUNCT_ONLY_RE.match(tgt_clean)):
            rejects["empty_or_punct_target"] += 1
            continue

        n_chars = len(src_clean)
        if n_chars < cfg.min_chars:
            rejects["too_short"] += 1
            continue
        if n_chars > cfg.max_chars:
            rejects["too_long"] += 1
            continue

        lang_ok, lang_reason = check_language(src_clean, cfg.lang, cfg.min_lang_ratio, cfg.max_cjk_for_en)
        if not lang_ok:
            rejects[lang_reason or "lang_mismatch"] += 1
            continue

        exact_key = f"{src_clean}\t{tgt_clean}" if tgt_clean is not None else src_clean
        if cfg.dedup_exact and exact_key in seen_exact:
            rejects["duplicate_exact"] += 1
            continue

        norm_key = normalized_dedup_key(src_clean)
        if cfg.dedup_normalized and norm_key and norm_key in seen_norm:
            rejects["duplicate_normalized"] += 1
            continue

        seen_exact.add(exact_key)
        if norm_key:
            seen_norm.add(norm_key)

        bucket = assign_bucket(n_chars, cfg.short_max, cfg.medium_max)
        kept.append(CleanRecord(src=src_clean, tgt=tgt_clean, bucket=bucket, char_len=n_chars))

    bucket_counts = Counter(r.bucket for r in kept)
    stats = {
        "total_raw": total_raw,
        "kept_after_clean": len(kept),
        "dropped_total": total_raw - len(kept),
        "rejection_breakdown": dict(sorted(rejects.items())),
        "clean_buckets": {b: bucket_counts.get(b, 0) for b in ("short", "medium", "long")},
    }
    return kept, stats


# ---------------------------------------------------------------------------
# 4. Length-Stratified Balanced Sampling
# ---------------------------------------------------------------------------

def stratified_sample(
    records: Sequence[CleanRecord],
    max_samples: int,
    seed: int = 42,
) -> Tuple[List[CleanRecord], Dict[str, int]]:
    """
    Balanced water-filling sampling across (short, medium, long) buckets.
    If max_samples <= 0 or >= len(records), returns all records (shuffled deterministically).
    """
    rng = random.Random(seed)
    buckets: Dict[str, List[CleanRecord]] = {"short": [], "medium": [], "long": []}
    for r in records:
        buckets[r.bucket].append(r)

    for b in buckets:
        rng.shuffle(buckets[b])

    if max_samples <= 0 or max_samples >= len(records):
        selected = buckets["short"] + buckets["medium"] + buckets["long"]
        rng.shuffle(selected)
        return selected, {b: len(buckets[b]) for b in ("short", "medium", "long")}

    # Water-filling balanced allocation across non-empty buckets
    remaining = max_samples
    taken: Dict[str, int] = {"short": 0, "medium": 0, "long": 0}
    active = [b for b in ("short", "medium", "long") if len(buckets[b]) > 0]

    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: List[str] = []
        for b in active:
            if remaining <= 0:
                break
            avail = len(buckets[b]) - taken[b]
            give = min(avail, share, remaining)
            taken[b] += give
            remaining -= give
            if len(buckets[b]) - taken[b] > 0:
                next_active.append(b)
        active = next_active

    selected: List[CleanRecord] = []
    for b in ("short", "medium", "long"):
        selected.extend(buckets[b][: taken[b]])
    rng.shuffle(selected)
    return selected, taken


# ---------------------------------------------------------------------------
# 5. Input Loaders (TXT / TSV / JSONL / HuggingFace `datasets`) & TSV Export
# ---------------------------------------------------------------------------

def _detect_format(path: Path, explicit_fmt: str) -> str:
    if explicit_fmt != "auto":
        return explicit_fmt
    ext = path.suffix.lower()
    if ext in (".jsonl", ".json"):
        return "jsonl"
    if ext == ".tsv":
        return "tsv"
    return "txt"


def iter_file_records(
    paths: Sequence[Path],
    input_format: str = "auto",
    src_col: int = 0,
    tgt_col: Optional[int] = None,
    src_key: Optional[str] = None,
    tgt_key: Optional[str] = None,
) -> Iterable[RawRecord]:
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        fmt = _detect_format(path, input_format)
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.rstrip("\r\n")
                if fmt == "jsonl":
                    if not line.strip():
                        yield RawRecord(src="", source_tag=path.name)
                        continue
                    obj = json.loads(line)
                    if src_key:
                        src = str(obj.get(src_key, ""))
                    else:
                        src = str(obj.get("src") or obj.get("source") or obj.get("text") or obj.get("en") or "")
                    tgt: Optional[str] = None
                    if tgt_key:
                        tgt = str(obj.get(tgt_key, ""))
                    elif "tgt" in obj or "target" in obj:
                        tgt = str(obj.get("tgt") or obj.get("target") or "")
                    yield RawRecord(src=src, tgt=tgt, source_tag=path.name)
                elif fmt == "tsv":
                    parts = line.split("\t")
                    src = parts[src_col] if src_col < len(parts) else ""
                    tgt = None
                    if tgt_col is not None:
                        tgt = parts[tgt_col] if tgt_col < len(parts) else ""
                    elif len(parts) >= 2 and src_col == 0:
                        tgt = parts[1]
                    yield RawRecord(src=src, tgt=tgt, source_tag=path.name)
                else:
                    yield RawRecord(src=line, tgt=None, source_tag=path.name)


def iter_hf_records(
    dataset_name: str,
    hf_config: Optional[str] = None,
    hf_split: str = "train",
    hf_streaming: bool = False,
    hf_limit: int = 0,
    src_key: Optional[str] = None,
    tgt_key: Optional[str] = None,
) -> Iterable[RawRecord]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Loading HuggingFace datasets requires the `datasets` package. "
            "Install it via `pip install datasets`."
        ) from exc

    ds = load_dataset(dataset_name, hf_config, split=hf_split, streaming=hf_streaming)
    for idx, row in enumerate(ds):
        if hf_limit > 0 and idx >= hf_limit:
            break
        if isinstance(row, dict) and "translation" in row and isinstance(row["translation"], dict):
            tr = row["translation"]
            s_key = src_key or ("en" if "en" in tr else next(iter(tr.keys()), ""))
            src = str(tr.get(s_key, ""))
            tgt = str(tr.get(tgt_key, "")) if tgt_key else None
        else:
            if src_key:
                src = str(row.get(src_key, ""))
            else:
                src = str(row.get("src") or row.get("source") or row.get("text") or row.get("sentence") or "")
            tgt = str(row.get(tgt_key, "")) if tgt_key else None
        yield RawRecord(src=src, tgt=tgt, source_tag=f"hf:{dataset_name}")


def write_tsv(records: Sequence[CleanRecord], output_path: Path, force_single_col: bool = False) -> Tuple[int, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_tgt = (not force_single_col) and any(r.tgt is not None for r in records)
    cols = 2 if has_tgt else 1
    with output_path.open("w", encoding="utf-8") as f:
        for r in records:
            s = r.src.replace("\t", " ").replace("\n", " ")
            if has_tgt:
                t = (r.tgt or "").replace("\t", " ").replace("\n", " ")
                f.write(f"{s}\t{t}\n")
            else:
                f.write(f"{s}\n")
    return len(records), cols


# ---------------------------------------------------------------------------
# 6. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pan NMT Source Corpus Cleaning, Deduplication & Length-Stratified Sampling Tool"
    )
    p.add_argument(
        "--input",
        type=Path,
        nargs="+",
        action="extend",
        default=None,
        help="Input file path(s) (TXT / TSV / JSONL; repeatable or space-separated)",
    )
    p.add_argument("--input_format", choices=["auto", "txt", "tsv", "jsonl"], default="auto")
    p.add_argument("--src_col", type=int, default=0, help="Source column index for TSV input (default: 0)")
    p.add_argument("--tgt_col", type=int, default=None, help="Optional target column index for bilingual TSV input")
    p.add_argument("--src_key", type=str, default=None, help="JSONL / HF dataset key for source text")
    p.add_argument("--tgt_key", type=str, default=None, help="Optional JSONL / HF dataset key for target text")

    # Optional HuggingFace datasets hook
    p.add_argument("--hf_dataset", type=str, default=None, help="Optional HuggingFace dataset name (requires `datasets`)")
    p.add_argument("--hf_config", type=str, default=None, help="Optional HuggingFace dataset config/subset name")
    p.add_argument("--hf_split", type=str, default="train", help="HuggingFace dataset split (default: train)")
    p.add_argument("--hf_streaming", action="store_true", help="Stream HuggingFace dataset without full download")
    p.add_argument("--hf_limit", type=int, default=0, help="Max raw rows to read from HF dataset (0 = unlimited)")

    # Cleaning & filtering options
    p.add_argument("--lang", choices=["en", "zh", "any"], default="en", help="Target script filter for source text")
    p.add_argument("--min_chars", type=int, default=8, help="Minimum source character length after cleaning")
    p.add_argument("--max_chars", type=int, default=512, help="Maximum source character length after cleaning")
    p.add_argument("--min_lang_ratio", type=float, default=None, help="Override script ratio threshold (default: 0.60 en / 0.45 zh)")
    p.add_argument("--no_norm_dedup", action="store_true", help="Disable case/punctuation-normalized deduplication")

    # Length-stratified sampling options
    p.add_argument("--short_max", type=int, default=48, help="Max chars for 'short' bucket (default: 48)")
    p.add_argument("--medium_max", type=int, default=128, help="Max chars for 'medium' bucket (default: 128)")
    p.add_argument("--max_samples", type=int, default=0, help="Max output samples after stratified sampling (0 = keep all)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for stratified sampling")

    # Output & dry-run
    p.add_argument("--output", type=Path, default=Path("src_clean.tsv"), help="Output TSV path for distill_pipeline.py")
    p.add_argument("--single_col", action="store_true", help="Force 1-column source-only TSV output even if input has 2 columns")
    p.add_argument("--dry_run", action="store_true", help="Run offline on built-in noisy + multi-length simulated corpus")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    if args.short_max >= args.medium_max:
        print(f"Error: --short_max ({args.short_max}) must be < --medium_max ({args.medium_max}).", file=sys.stderr)
        return 2

    if args.dry_run:
        raw_iter: Iterable[RawRecord] = (RawRecord(src=s, source_tag="dry_run") for s in _DRY_RUN_CORPUS)
        mode_label = "DRY-RUN (built-in simulated corpus)"
    elif args.input:
        raw_iter = iter_file_records(
            args.input,
            input_format=args.input_format,
            src_col=args.src_col,
            tgt_col=args.tgt_col,
            src_key=args.src_key,
            tgt_key=args.tgt_key,
        )
        mode_label = f"LOCAL FILES ({len(args.input)} file(s))"
    elif args.hf_dataset:
        try:
            raw_iter = iter_hf_records(
                dataset_name=args.hf_dataset,
                hf_config=args.hf_config,
                hf_split=args.hf_split,
                hf_streaming=args.hf_streaming,
                hf_limit=args.hf_limit,
                src_key=args.src_key,
                tgt_key=args.tgt_key,
            )
        except ImportError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        mode_label = f"HF DATASET ({args.hf_dataset}, split={args.hf_split})"
    else:
        print("Error: Provide --input <path...>, --hf_dataset <name>, or --dry_run.", file=sys.stderr)
        return 2

    cfg = CleanConfig(
        lang=args.lang,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        min_lang_ratio=args.min_lang_ratio,
        dedup_exact=True,
        dedup_normalized=not args.no_norm_dedup,
        short_max=args.short_max,
        medium_max=args.medium_max,
    )

    clean_records, stats = clean_and_filter(raw_iter, cfg)
    sampled, sampled_buckets = stratified_sample(clean_records, max_samples=args.max_samples, seed=args.seed)
    written, cols = write_tsv(sampled, args.output, force_single_col=args.single_col)
    elapsed = time.perf_counter() - t0

    lengths = [r.char_len for r in sampled]
    if lengths:
        len_summary = (
            f"min={min(lengths)}, median={statistics.median(lengths):.1f}, "
            f"mean={statistics.mean(lengths):.1f}, max={max(lengths)}"
        )
    else:
        len_summary = "empty"

    print(f"=== Pan Corpus Preparation [{mode_label}] ===")
    print(
        f"Filter Config   : lang={cfg.lang}, chars=[{cfg.min_chars}, {cfg.max_chars}], "
        f"buckets=(short<={cfg.short_max}, medium<={cfg.medium_max}, long>{cfg.medium_max}), "
        f"norm_dedup={cfg.dedup_normalized}"
    )
    print(
        f"Cleaning Result : {stats['kept_after_clean']}/{stats['total_raw']} kept "
        f"({stats['dropped_total']} dropped)"
    )
    print(f"Reject Breakdown: {json.dumps(stats['rejection_breakdown'], ensure_ascii=False)}")
    print(f"Clean Buckets   : {json.dumps(stats['clean_buckets'], ensure_ascii=False)}")
    print(
        f"Sampled Buckets : {json.dumps(sampled_buckets, ensure_ascii=False)} "
        f"(max_samples={args.max_samples or 'all'}, seed={args.seed})"
    )
    print(f"Char Length Dist: {len_summary}")
    print(f"Output TSV      : {args.output} ({written} rows, {cols} col(s)) | Elapsed: {elapsed:.4f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
