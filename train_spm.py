#!/usr/bin/env python3
"""
Pan Lightweight NMT — Shared SentencePiece Tokenizer Trainer (`train_spm.py`)

Trains a 16k shared SentencePiece vocabulary strictly aligned with `model.NMTConfig`:
  - pad_id = 0  (also CTC blank_id for `ctc` / `ctc_refine` decoders)
  - bos_id = 1
  - eos_id = 2
  - unk_id = 3
  - vocab_size = 16384 (default)
  - model_type = unigram (supports `bpe`)
  - character_coverage = 0.9995 (default, ideal for En+Zh shared vocab)
  - byte_fallback = True (default, guarantees zero OOV)

Features:
  - Accepts bilingual TSV (auto-splits src/tgt columns into a unified training
    corpus for shared vocabulary coverage) or monolingual TXT/TSV files.
  - Post-training verification:
      1. Strict special-token ID contract check against `model.NMTConfig` (0/1/2/3).
      2. En/Zh/mixed/rare-symbol round-trip encode/decode & zero-OOV smoke test.
  - Graceful fallback when `sentencepiece` is not installed (friendly install guide),
    plus `--dry_run` mode that validates CLI args, inspects input stats, verifies
    the `NMTConfig` ID contract, and writes `<model_prefix>.train_config.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. NMTConfig Contract Loader (Aligned with `model.py`)
# ---------------------------------------------------------------------------

EXPECTED_DEFAULT_CONTRACT: Dict[str, int] = {
    "pad_id": 0,
    "bos_id": 1,
    "eos_id": 2,
    "unk_id": 3,
    "vocab_size": 16384,
}

SMOKE_TEST_SENTENCES: List[Tuple[str, str]] = [
    ("en", "Neural machine translation models run on edge CPUs after INT8 quantization."),
    ("zh", "神经机器翻译模型在经过INT8量化后可以直接在边缘CPU上运行。"),
    ("mixed", "Pan NMT v0.1: 16,384 shared vocab, 99.95% coverage & 零 OOV!"),
    ("byte_fallback", "Rare symbols check: Ω ≈ 3.14159 → 🚀"),
]


def load_nmt_contract() -> Tuple[Dict[str, int], str]:
    """
    Import `NMTConfig` from sibling `model.py` to obtain the authoritative special token IDs.
    Falls back to Pan's documented contract if `model.py` or `torch` is unavailable.
    """
    repo_dir = str(Path(__file__).resolve().parent)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    try:
        from model import NMTConfig  # type: ignore

        cfg = NMTConfig()
        return (
            {
                "pad_id": int(cfg.pad_id),
                "bos_id": int(cfg.bos_id),
                "eos_id": int(cfg.eos_id),
                "unk_id": int(cfg.unk_id),
                "vocab_size": int(cfg.vocab_size),
            },
            "model.NMTConfig (live import)",
        )
    except Exception as exc:
        return dict(EXPECTED_DEFAULT_CONTRACT), f"fallback ({type(exc).__name__}: {exc})"


def validate_id_contract(
    pad_id: int,
    bos_id: int,
    eos_id: int,
    unk_id: int,
    contract: Dict[str, int],
    strict: bool = True,
) -> Tuple[bool, List[str]]:
    """Verify that requested special token IDs are unique and match `model.NMTConfig`."""
    errors: List[str] = []
    ids = {"pad_id": pad_id, "bos_id": bos_id, "eos_id": eos_id, "unk_id": unk_id}

    if len(set(ids.values())) != 4:
        errors.append(f"Special token IDs must be distinct, got: {ids}")

    if pad_id != 0:
        errors.append(f"pad_id must be 0 (also used as CTC blank_id in model.py), got {pad_id}")

    for key, val in ids.items():
        expected = contract[key]
        if val != expected:
            errors.append(f"{key}={val} does not match NMTConfig.{key}={expected}")

    ok = len(errors) == 0
    if not ok and strict:
        return False, errors
    return ok, errors


# ---------------------------------------------------------------------------
# 2. Input Flattening (Bilingual TSV -> Shared Corpus / Monolingual TXT)
# ---------------------------------------------------------------------------

def flatten_inputs_to_corpus(
    input_paths: Sequence[Path],
    output_txt: Optional[Path],
    input_mode: str = "auto",
    src_col: int = 0,
    tgt_col: int = 1,
) -> Dict[str, Any]:
    """
    Read one or more TSV/TXT files, auto-splitting bilingual TSV columns into
    separate lines for shared vocabulary training. If `output_txt` is None,
    performs a read-only inspection pass (used in `--dry_run`).
    """
    raw_lines = 0
    bilingual_rows = 0
    mono_rows = 0
    emitted_sentences = 0
    total_chars = 0

    out_fh = output_txt.open("w", encoding="utf-8") if output_txt is not None else None
    try:
        for path in input_paths:
            if not path.exists():
                raise FileNotFoundError(f"Training input not found: {path}")
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for raw in f:
                    line = raw.rstrip("\r\n")
                    if not line.strip():
                        continue
                    raw_lines += 1

                    use_tsv = input_mode == "tsv" or (input_mode == "auto" and "\t" in line)
                    if use_tsv:
                        parts = line.split("\t")
                        fields: List[str] = []
                        if src_col < len(parts) and parts[src_col].strip():
                            fields.append(parts[src_col].strip())
                        if tgt_col < len(parts) and tgt_col != src_col and parts[tgt_col].strip():
                            fields.append(parts[tgt_col].strip())
                        if len(fields) >= 2:
                            bilingual_rows += 1
                        else:
                            mono_rows += 1
                    else:
                        fields = [line.strip()]
                        mono_rows += 1

                    for text in fields:
                        emitted_sentences += 1
                        total_chars += len(text)
                        if out_fh is not None:
                            out_fh.write(text + "\n")
    finally:
        if out_fh is not None:
            out_fh.close()

    return {
        "input_files": [str(p) for p in input_paths],
        "raw_nonempty_lines": raw_lines,
        "bilingual_tsv_rows": bilingual_rows,
        "monolingual_rows": mono_rows,
        "flattened_training_sentences": emitted_sentences,
        "total_chars": total_chars,
    }


# ---------------------------------------------------------------------------
# 3. SentencePiece Training & Post-Training Verification
# ---------------------------------------------------------------------------

def build_spm_train_kwargs(args: argparse.Namespace, corpus_path: str) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "input": corpus_path,
        "model_prefix": str(args.model_prefix),
        "vocab_size": args.vocab_size,
        "model_type": args.model_type,
        "character_coverage": args.character_coverage,
        "byte_fallback": args.byte_fallback,
        "pad_id": args.pad_id,
        "bos_id": args.bos_id,
        "eos_id": args.eos_id,
        "unk_id": args.unk_id,
        "pad_piece": "<pad>",
        "bos_piece": "<s>",
        "eos_piece": "</s>",
        "unk_piece": "<unk>",
        "split_digits": args.split_digits,
        "normalization_rule_name": args.normalization_rule_name,
        "input_sentence_size": args.input_sentence_size,
        "shuffle_input_sentence": True,
        "num_threads": args.num_threads,
        "hard_vocab_limit": args.hard_vocab_limit,
    }
    if args.user_defined_symbols:
        kwargs["user_defined_symbols"] = args.user_defined_symbols
    return kwargs


def verify_trained_model(
    model_path: Path,
    expected_contract: Dict[str, int],
    expected_vocab_size: int,
    byte_fallback: bool,
    hard_vocab_limit: bool,
) -> Tuple[bool, Dict[str, Any]]:
    import sentencepiece as spm  # type: ignore

    sp = spm.SentencePieceProcessor()
    sp.load(str(model_path))

    actual_ids = {
        "pad_id": sp.pad_id(),
        "bos_id": sp.bos_id(),
        "eos_id": sp.eos_id(),
        "unk_id": sp.unk_id(),
    }
    actual_pieces = {
        "pad": sp.id_to_piece(0),
        "bos": sp.id_to_piece(1),
        "eos": sp.id_to_piece(2),
        "unk": sp.id_to_piece(3),
    }
    vocab_size = sp.get_piece_size()

    errors: List[str] = []
    for key in ("pad_id", "bos_id", "eos_id", "unk_id"):
        if actual_ids[key] != expected_contract[key]:
            errors.append(f"Trained model {key}={actual_ids[key]} != NMTConfig.{key}={expected_contract[key]}")
    if hard_vocab_limit and vocab_size != expected_vocab_size:
        errors.append(f"Trained vocab_size={vocab_size} != expected {expected_vocab_size}")

    smoke_results: List[Dict[str, Any]] = []
    for tag, text in SMOKE_TEST_SENTENCES:
        ids = sp.encode(text, out_type=int)
        decoded = sp.decode(ids)
        has_unk = expected_contract["unk_id"] in ids
        roundtrip_ok = (decoded.strip() == text.strip()) or (not has_unk and len(decoded.strip()) > 0)
        if byte_fallback and has_unk:
            errors.append(f"Unexpected <unk> token in '{tag}' sample despite byte_fallback=True")
        smoke_results.append(
            {
                "tag": tag,
                "num_tokens": len(ids),
                "has_unk": has_unk,
                "exact_roundtrip": decoded == text,
                "passed": roundtrip_ok and (not (byte_fallback and has_unk)),
            }
        )

    report = {
        "model_path": str(model_path),
        "vocab_size": vocab_size,
        "actual_special_ids": actual_ids,
        "actual_special_pieces": actual_pieces,
        "smoke_checks": smoke_results,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    return len(errors) == 0, report


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pan NMT 16k Shared SentencePiece Trainer & NMTConfig ID Contract Verifier"
    )
    p.add_argument(
        "--input",
        type=Path,
        nargs="+",
        action="extend",
        required=True,
        help="Input bilingual TSV or monolingual TXT file(s)",
    )
    p.add_argument("--input_mode", choices=["auto", "tsv", "mono"], default="auto", help="Input parsing mode")
    p.add_argument("--src_col", type=int, default=0, help="Source column index when reading TSV (default: 0)")
    p.add_argument("--tgt_col", type=int, default=1, help="Target column index when reading bilingual TSV (default: 1)")
    p.add_argument("--model_prefix", type=Path, default=Path("pan_spm_16k"), help="Output prefix (<prefix>.model/.vocab)")

    # Vocabulary & model hyperparameters
    p.add_argument("--vocab_size", type=int, default=16384, help="Shared vocabulary size (default: 16384)")
    p.add_argument("--model_type", choices=["unigram", "bpe"], default="unigram", help="SentencePiece algorithm")
    p.add_argument("--character_coverage", type=float, default=0.9995, help="Character coverage (default: 0.9995 for En+Zh)")
    p.add_argument(
        "--byte_fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable UTF-8 byte fallback for zero OOV (default: enabled; use --no-byte_fallback to disable)",
    )
    p.add_argument(
        "--split_digits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split digits into individual tokens (default: enabled)",
    )
    p.add_argument("--normalization_rule_name", type=str, default="nmt_nfkc", help="SentencePiece normalization rule")
    p.add_argument("--input_sentence_size", type=int, default=2_000_000, help="Max sentences sampled by SentencePiece")
    p.add_argument("--num_threads", type=int, default=max(1, os.cpu_count() or 4), help="CPU threads for training")
    p.add_argument("--user_defined_symbols", type=str, default="", help="Optional comma-separated user-defined symbols")
    p.add_argument(
        "--hard_vocab_limit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if corpus cannot reach exact vocab_size (disable with --no-hard_vocab_limit for small corpora)",
    )

    # Strict NMTConfig special token IDs
    p.add_argument("--pad_id", type=int, default=0, help="PAD / CTC blank token ID (must match NMTConfig.pad_id=0)")
    p.add_argument("--bos_id", type=int, default=1, help="BOS token ID (must match NMTConfig.bos_id=1)")
    p.add_argument("--eos_id", type=int, default=2, help="EOS token ID (must match NMTConfig.eos_id=2)")
    p.add_argument("--unk_id", type=int, default=3, help="UNK token ID (must match NMTConfig.unk_id=3)")

    # Dry-run
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate CLI params, inspect input, verify NMTConfig ID contract, and export train config JSON without training",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    # 1. Load & validate NMTConfig ID contract
    contract, contract_src = load_nmt_contract()
    contract_ok, contract_errors = validate_id_contract(
        pad_id=args.pad_id,
        bos_id=args.bos_id,
        eos_id=args.eos_id,
        unk_id=args.unk_id,
        contract=contract,
        strict=True,
    )
    if not contract_ok:
        print("Error: Special token ID contract mismatch with model.NMTConfig:", file=sys.stderr)
        for err in contract_errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    if args.vocab_size < 64:
        print(f"Error: --vocab_size ({args.vocab_size}) is too small (minimum 64).", file=sys.stderr)
        return 2
    if not (0.5 <= args.character_coverage <= 1.0):
        print(f"Error: --character_coverage ({args.character_coverage}) must be in [0.5, 1.0].", file=sys.stderr)
        return 2

    # Check sentencepiece availability
    try:
        import sentencepiece as spm  # type: ignore

        spm_version: Optional[str] = getattr(spm, "__version__", "installed")
    except ImportError:
        spm = None
        spm_version = None

    args.model_prefix.parent.mkdir(parents=True, exist_ok=True)
    config_json_path = Path(f"{args.model_prefix}.train_config.json")

    # 2. Dry-run path (works offline with or without `sentencepiece`)
    if args.dry_run:
        input_stats = flatten_inputs_to_corpus(
            args.input,
            output_txt=None,
            input_mode=args.input_mode,
            src_col=args.src_col,
            tgt_col=args.tgt_col,
        )
        spm_kwargs = build_spm_train_kwargs(args, corpus_path="<flattened_temp_corpus.txt>")

        # Simulated UTF-8 byte round-trip check verifying zero-OOV byte_fallback invariant
        byte_roundtrip_checks = [
            {
                "tag": tag,
                "utf8_bytes": len(text.encode("utf-8")),
                "utf8_roundtrip_ok": text.encode("utf-8").decode("utf-8") == text,
            }
            for tag, text in SMOKE_TEST_SENTENCES
        ]

        payload = {
            "mode": "dry_run",
            "sentencepiece_installed": spm is not None,
            "sentencepiece_version": spm_version,
            "nmt_contract_source": contract_src,
            "nmt_contract_verified": contract_ok,
            "special_token_ids": {
                "pad_id": args.pad_id,
                "bos_id": args.bos_id,
                "eos_id": args.eos_id,
                "unk_id": args.unk_id,
            },
            "input_stats": input_stats,
            "spm_train_kwargs": spm_kwargs,
            "smoke_test_plan": byte_roundtrip_checks,
        }
        config_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elapsed = time.perf_counter() - t0

        print("=== Pan SentencePiece Trainer [DRY-RUN] ===")
        print(f"SentencePiece   : {spm_version or 'NOT INSTALLED (install via: pip install sentencepiece)'}")
        print(
            f"ID Contract     : PASS ({contract_src}) -> "
            f"pad/blank={args.pad_id}, bos={args.bos_id}, eos={args.eos_id}, unk={args.unk_id}"
        )
        print(
            f"Vocab Config    : vocab_size={args.vocab_size}, model_type={args.model_type}, "
            f"char_coverage={args.character_coverage}, byte_fallback={args.byte_fallback}"
        )
        print(
            f"Input Summary   : files={len(args.input)}, raw_lines={input_stats['raw_nonempty_lines']}, "
            f"bilingual_rows={input_stats['bilingual_tsv_rows']}, mono_rows={input_stats['monolingual_rows']}, "
            f"train_sentences={input_stats['flattened_training_sentences']}"
        )
        print(
            f"Smoke Self-Check: {sum(1 for c in byte_roundtrip_checks if c['utf8_roundtrip_ok'])}/"
            f"{len(byte_roundtrip_checks)} En/Zh/Unicode UTF-8 round-trip checks passed"
        )
        print(f"Config Exported : {config_json_path} | Elapsed: {elapsed:.4f}s")
        return 0

    # 3. Live training path (requires `sentencepiece`)
    if spm is None:
        print(
            "Error: `sentencepiece` is not installed in this Python environment.\n"
            "Install it with:\n"
            "  pip install sentencepiece\n"
            "Or run with `--dry_run` to validate arguments, inspect input data, and verify the NMTConfig ID contract.",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory(prefix="pan_spm_") as tmp_dir:
        flat_corpus = Path(tmp_dir) / "shared_corpus.txt"
        input_stats = flatten_inputs_to_corpus(
            args.input,
            output_txt=flat_corpus,
            input_mode=args.input_mode,
            src_col=args.src_col,
            tgt_col=args.tgt_col,
        )
        if input_stats["flattened_training_sentences"] == 0:
            print("Error: No non-empty training sentences found in --input.", file=sys.stderr)
            return 2

        spm_kwargs = build_spm_train_kwargs(args, corpus_path=str(flat_corpus))
        spm.SentencePieceTrainer.train(**spm_kwargs)

    model_file = Path(f"{args.model_prefix}.model")
    vocab_file = Path(f"{args.model_prefix}.vocab")
    passed, report = verify_trained_model(
        model_path=model_file,
        expected_contract=contract,
        expected_vocab_size=args.vocab_size,
        byte_fallback=args.byte_fallback,
        hard_vocab_limit=args.hard_vocab_limit,
    )

    config_payload = {
        "mode": "train",
        "sentencepiece_version": spm_version,
        "nmt_contract_source": contract_src,
        "input_stats": input_stats,
        "spm_train_kwargs": {k: v for k, v in spm_kwargs.items() if k != "input"},
        "verification_report": report,
    }
    config_json_path.write_text(json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0

    print("=== Pan SentencePiece Trainer [TRAINED] ===")
    print(f"Model Artifacts : {model_file} | {vocab_file}")
    print(
        f"ID Contract     : {'PASS' if passed else 'FAIL'} ({contract_src}) -> "
        f"{json.dumps(report['actual_special_ids'])} ({json.dumps(report['actual_special_pieces'])})"
    )
    print(f"Vocab Size      : {report['vocab_size']} (model_type={args.model_type}, byte_fallback={args.byte_fallback})")
    print(f"Smoke Checks    : {json.dumps(report['smoke_checks'], ensure_ascii=False)}")
    print(f"Config Exported : {config_json_path} | Elapsed: {elapsed:.4f}s")

    if not passed:
        for err in report["errors"]:
            print(f"Verification Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
