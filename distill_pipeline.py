#!/usr/bin/env python3
"""
Pan Lightweight NMT — Sequence-Level Knowledge Distillation Data Pipeline

Features:
  1. OpenAI-compatible LLM teacher client (vLLM / SGLang / Ollama / OpenAI API)
     with concurrent single- or multi-candidate generation (SDK optional; stdlib
     urllib fallback included).
  2. Heuristic data cleaning & filtering:
     - Empty / whitespace-only / punctuation-only target filtering
     - Exact / normalized source-target copy filtering
     - Length-ratio anomaly detection (script-aware char & token ratio)
     - N-gram repetition & degeneration loop detection
  3. Pluggable Minimum Bayes Risk (MBR) reranking & quality scoring interface:
     - Default zero-dependency character n-gram chrF MBR reranker
     - External COMET-Kiwi reference-free QE scorer hook (unbabel-comet)
     - Hybrid (chrF-MBR + COMET-Kiwi) scoring mode
  4. Offline `--dry_run` simulation mode to verify the full pipeline
     (Generate -> Clean/Filter -> MBR Rerank -> Export TSV/JSONL) on CPU.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Data Structures
# ---------------------------------------------------------------------------

@dataclass
class SourceSample:
    sample_id: str
    src: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FilterResult:
    passed: bool
    reason: Optional[str] = None


@dataclass
class ScoredCandidate:
    text: str
    score: float
    detail: Dict[str, float] = field(default_factory=dict)


@dataclass
class DistillRecord:
    sample_id: str
    src: str
    tgt: Optional[str]
    score: float
    num_raw_candidates: int
    num_clean_candidates: int
    rejected_reasons: List[str] = field(default_factory=list)
    all_scored: List[Dict[str, Any]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 2. Heuristic Cleaning & Filtering
# ---------------------------------------------------------------------------

_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CHATTER_PREFIXES = (
    "translation:",
    "translated text:",
    "here is the translation:",
    "here's the translation:",
    "译文：",
    "翻译：",
    "翻译结果：",
)


def normalize_text(text: str) -> str:
    text = text.strip()
    text = _WHITESPACE_RE.sub(" ", text)
    return text


def strip_llm_chatter(text: str) -> str:
    """Lightly strip common LLM wrapper prefixes/quotes without altering content."""
    s = normalize_text(text)
    lower = s.lower()
    for prefix in _CHATTER_PREFIXES:
        if lower.startswith(prefix):
            s = s[len(prefix):].strip()
            lower = s.lower()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "“" and s[-1] == "”")):
        s = s[1:-1].strip()
    return s


def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = len(_CJK_CHAR_RE.findall(text))
    return cjk / max(1, len(text))


def _effective_length(text: str) -> float:
    """
    Script-aware effective length so Latin<->CJK pairs have balanced ratios.
    Each CJK character carries ~2.5x Latin character information density.
    """
    cjk = len(_CJK_CHAR_RE.findall(text))
    non_cjk = len(text) - cjk
    return non_cjk + 2.5 * cjk


def _max_ngram_repeat_ratio(units: Sequence[str], n: int) -> float:
    if len(units) < n * 2:
        return 0.0
    ngrams = [tuple(units[i:i + n]) for i in range(len(units) - n + 1)]
    total = len(ngrams)
    if total == 0:
        return 0.0
    counts = Counter(ngrams)
    repeated_occurrences = sum(c - 1 for c in counts.values() if c > 1)
    return repeated_occurrences / total


def _has_consecutive_ngram_loop(units: Sequence[str], min_n: int = 2, max_n: int = 8, max_repeats: int = 3) -> bool:
    """Detect degenerate consecutive looping patterns like 'ABC ABC ABC ABC'."""
    length = len(units)
    for n in range(min_n, min(max_n, length // max_repeats) + 1):
        i = 0
        while i <= length - n * (max_repeats + 1):
            pattern = units[i:i + n]
            reps = 1
            j = i + n
            while j + n <= length and units[j:j + n] == pattern:
                reps += 1
                j += n
            if reps > max_repeats:
                return True
            i += 1
    return False


@dataclass
class FilterConfig:
    min_chars: int = 2
    max_chars: int = 1024
    min_len_ratio: float = 0.35
    max_len_ratio: float = 2.8
    max_char_ngram_repeat_ratio: float = 0.45
    max_word_ngram_repeat_ratio: float = 0.40
    max_consecutive_repeats: int = 3
    check_exact_copy: bool = True
    strip_chatter: bool = True


class HeuristicFilter:
    """Fast, zero-dependency heuristic cleaner & filter for LLM-distilled pairs."""

    def __init__(self, cfg: Optional[FilterConfig] = None):
        self.cfg = cfg or FilterConfig()

    def clean(self, text: str) -> str:
        return strip_llm_chatter(text) if self.cfg.strip_chatter else normalize_text(text)

    def check(self, src: str, tgt: str) -> FilterResult:
        src_clean = normalize_text(src)
        tgt_clean = self.clean(tgt)

        # 1. Empty / punctuation-only target
        if not tgt_clean or _PUNCT_ONLY_RE.match(tgt_clean):
            return FilterResult(False, "empty_or_punct_only")

        if len(tgt_clean) < self.cfg.min_chars or len(tgt_clean) > self.cfg.max_chars:
            return FilterResult(False, "char_length_out_of_bounds")

        # 2. Exact / normalized source copy
        if self.cfg.check_exact_copy:
            src_norm = re.sub(r"[\W_]+", "", src_clean.lower())
            tgt_norm = re.sub(r"[\W_]+", "", tgt_clean.lower())
            if src_norm and src_norm == tgt_norm:
                return FilterResult(False, "exact_source_copy")

        # 3. Script-aware length ratio anomaly
        src_eff = max(1.0, _effective_length(src_clean))
        tgt_eff = max(1.0, _effective_length(tgt_clean))
        ratio = tgt_eff / src_eff
        if ratio < self.cfg.min_len_ratio:
            return FilterResult(False, "length_ratio_too_short")
        if ratio > self.cfg.max_len_ratio:
            return FilterResult(False, "length_ratio_too_long")

        # 4. N-gram repetition & degeneration loop detection
        chars = [c for c in tgt_clean if not c.isspace()]
        if _has_consecutive_ngram_loop(chars, min_n=2, max_n=10, max_repeats=self.cfg.max_consecutive_repeats):
            return FilterResult(False, "degeneration_char_loop")

        if len(chars) >= 16:
            char_rep = _max_ngram_repeat_ratio(chars, n=4)
            if char_rep > self.cfg.max_char_ngram_repeat_ratio:
                return FilterResult(False, "high_char_ngram_repetition")

        words = tgt_clean.split()
        if len(words) >= 8:
            if _has_consecutive_ngram_loop(words, min_n=1, max_n=5, max_repeats=self.cfg.max_consecutive_repeats):
                return FilterResult(False, "degeneration_word_loop")
            word_rep = _max_ngram_repeat_ratio(words, n=3)
            if word_rep > self.cfg.max_word_ngram_repeat_ratio:
                return FilterResult(False, "high_word_ngram_repetition")

        return FilterResult(True, None)


# ---------------------------------------------------------------------------
# 3. Pluggable MBR Reranking & Quality Scoring Interface
# ---------------------------------------------------------------------------

def _extract_char_ngrams(text: str, n: int) -> Counter:
    s = "".join(text.split())
    if len(s) < n:
        return Counter()
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf_sentence_score(hyp: str, ref: str, char_order: int = 6, beta: float = 2.0) -> float:
    """
    Zero-dependency sentence-level chrF score in [0.0, 1.0].
    Computes macro-averaged character n-gram precision & recall for n=1..char_order.
    """
    hyp_s = "".join(hyp.split())
    ref_s = "".join(ref.split())
    if not hyp_s or not ref_s:
        return 0.0

    max_n = min(char_order, max(len(hyp_s), len(ref_s)))
    prec_sum = 0.0
    rec_sum = 0.0
    active_orders = 0

    for n in range(1, max_n + 1):
        h_ng = _extract_char_ngrams(hyp_s, n)
        r_ng = _extract_char_ngrams(ref_s, n)
        h_tot = sum(h_ng.values())
        r_tot = sum(r_ng.values())
        if h_tot == 0 and r_tot == 0:
            continue
        active_orders += 1
        if h_tot == 0 or r_tot == 0:
            continue
        overlap = sum((h_ng & r_ng).values())
        prec_sum += overlap / h_tot
        rec_sum += overlap / r_tot

    if active_orders == 0:
        return 0.0
    avg_p = prec_sum / active_orders
    avg_r = rec_sum / active_orders
    if avg_p + avg_r == 0.0:
        return 0.0
    beta_sq = beta * beta
    return (1.0 + beta_sq) * avg_p * avg_r / (beta_sq * avg_p + avg_r)


class CandidateReranker(ABC):
    """Pluggable interface for MBR reranking / QE scoring of translation candidates."""

    @abstractmethod
    def score_candidates(self, src: str, candidates: Sequence[str]) -> List[ScoredCandidate]:
        """Return candidates sorted in descending order of quality/expected utility."""
        raise NotImplementedError

    def select_best(self, src: str, candidates: Sequence[str]) -> Optional[ScoredCandidate]:
        scored = self.score_candidates(src, candidates)
        return scored[0] if scored else None


class ChrFMBRReranker(CandidateReranker):
    """
    Zero-dependency Minimum Bayes Risk (MBR) reranker using pairwise character
    n-gram chrF utility:
        U(h_i) = mean_{j != i} chrF(h_i, h_j)
    """

    def __init__(self, char_order: int = 6, beta: float = 2.0):
        self.char_order = char_order
        self.beta = beta

    def score_candidates(self, src: str, candidates: Sequence[str]) -> List[ScoredCandidate]:
        n = len(candidates)
        if n == 0:
            return []
        if n == 1:
            return [ScoredCandidate(text=candidates[0], score=1.0, detail={"chrf_mbr": 1.0})]

        scored: List[ScoredCandidate] = []
        for i, hyp in enumerate(candidates):
            util_sum = 0.0
            for j, pseudo_ref in enumerate(candidates):
                if i == j:
                    continue
                util_sum += chrf_sentence_score(hyp, pseudo_ref, char_order=self.char_order, beta=self.beta)
            avg_util = util_sum / (n - 1)
            scored.append(ScoredCandidate(text=hyp, score=avg_util, detail={"chrf_mbr": round(avg_util, 4)}))

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored


class CometKiwiScorer(CandidateReranker):
    """
    Pluggable COMET-Kiwi reference-free QE scorer hook (requires `unbabel-comet`).
    Also accepts an optional custom `score_fn(src, candidates) -> List[float]` for
    dependency injection / remote QE microservice calls.
    """

    def __init__(
        self,
        model_name: str = "Unbabel/wmt22-cometkiwi-da",
        batch_size: int = 16,
        gpus: int = 0,
        score_fn: Optional[Callable[[str, Sequence[str]], List[float]]] = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.gpus = gpus
        self._custom_score_fn = score_fn
        self._model = None

    def _lazy_load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from comet import download_model, load_from_checkpoint  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "CometKiwiScorer requires `unbabel-comet`. Install it via `pip install unbabel-comet`, "
                "or pass a custom `score_fn` / use `--scorer chrf_mbr`."
            ) from exc
        ckpt_path = download_model(self.model_name)
        self._model = load_from_checkpoint(ckpt_path)
        return self._model

    def score_candidates(self, src: str, candidates: Sequence[str]) -> List[ScoredCandidate]:
        if not candidates:
            return []
        if self._custom_score_fn is not None:
            qe_scores = self._custom_score_fn(src, candidates)
        else:
            model = self._lazy_load()
            data = [{"src": src, "mt": cand} for cand in candidates]
            output = model.predict(data, batch_size=self.batch_size, gpus=self.gpus, progress_bar=False)
            qe_scores = [float(s) for s in output.scores]

        scored = [
            ScoredCandidate(text=cand, score=float(s), detail={"comet_kiwi": round(float(s), 4)})
            for cand, s in zip(candidates, qe_scores)
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored


class HybridMBRCometReranker(CandidateReranker):
    """Combines chrF-MBR consensus utility with COMET-Kiwi QE score."""

    def __init__(self, mbr_reranker: ChrFMBRReranker, qe_scorer: CometKiwiScorer, qe_weight: float = 0.6):
        self.mbr = mbr_reranker
        self.qe = qe_scorer
        self.qe_weight = qe_weight

    def score_candidates(self, src: str, candidates: Sequence[str]) -> List[ScoredCandidate]:
        if not candidates:
            return []
        mbr_map = {c.text: c.score for c in self.mbr.score_candidates(src, candidates)}
        qe_map = {c.text: c.score for c in self.qe.score_candidates(src, candidates)}
        scored: List[ScoredCandidate] = []
        for cand in candidates:
            m = mbr_map.get(cand, 0.0)
            q = qe_map.get(cand, 0.0)
            total = (1.0 - self.qe_weight) * m + self.qe_weight * q
            scored.append(
                ScoredCandidate(
                    text=cand,
                    score=total,
                    detail={"chrf_mbr": round(m, 4), "comet_kiwi": round(q, 4)},
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored


# ---------------------------------------------------------------------------
# 4. Rate Limiter & Teacher Backends (OpenAI-Compatible + Batching + Dry-Run)
# ---------------------------------------------------------------------------

class RateLimiter:
    """Thread-safe requests-per-minute (RPM) limiter for gateway/coding-plan APIs."""

    def __init__(self, rpm: float = 0.0):
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_time = 0.0

    def acquire(self) -> None:
        if self.min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_time - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_time = now + self.min_interval


def parse_extra_headers(raw_headers: Optional[Sequence[str]]) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    for item in raw_headers or []:
        if ":" not in item:
            raise ValueError(f"Invalid --extra_header '{item}'; expected 'Key: Value'.")
        k, v = item.split(":", 1)
        headers[k.strip()] = v.strip()
    return headers


def _extract_json_array(text: str) -> Optional[List[Any]]:
    """Robustly extract a JSON list (or {"translations": [...]}) from LLM output."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and isinstance(obj.get("translations"), list):
            return obj["translations"]
    except json.JSONDecodeError:
        pass
    m = re.search(r"\[.*\]", s, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass
    return None


class BaseTeacher(ABC):
    @abstractmethod
    def generate(self, src: str, num_candidates: int = 1) -> List[str]:
        raise NotImplementedError

    def generate_batch(self, srcs: Sequence[str], num_candidates: int = 1) -> List[List[str]]:
        return [self.generate(s, num_candidates=num_candidates) for s in srcs]


class OpenAICompatibleTeacher(BaseTeacher):
    """
    OpenAI-compatible chat completions client (vLLM / SGLang / OpenRouter /
    OpenCode Go / Command Code / Z.ai GLM-5.3-Flash, etc.).
    Supports custom HTTP headers, `reasoning_effort`, RPM rate limiting,
    and multi-sentence JSON batching.
    """

    def __init__(
        self,
        api_base: str,
        model: str,
        src_lang: str = "English",
        tgt_lang: str = "Chinese",
        api_key: Optional[str] = None,
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_tokens: int = 256,
        timeout: float = 60.0,
        max_retries: int = 4,
        reasoning_effort: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.reasoning_effort = None if reasoning_effort in (None, "", "none") else reasoning_effort
        self.extra_headers = dict(extra_headers or {})
        self.rate_limiter = rate_limiter or RateLimiter(0.0)
        self._sdk_client = self._try_init_sdk()

    def _try_init_sdk(self) -> Any:
        try:
            from openai import OpenAI  # type: ignore
            return OpenAI(
                base_url=self.api_base,
                api_key=self.api_key,
                timeout=self.timeout,
                default_headers=self.extra_headers or None,
            )
        except ImportError:
            return None

    def _build_messages(self, src: str) -> List[Dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    f"You are a professional {self.src_lang}-to-{self.tgt_lang} translator. "
                    f"Output ONLY the natural, accurate {self.tgt_lang} translation with no explanations."
                ),
            },
            {"role": "user", "content": src},
        ]

    def _build_batch_messages(self, srcs: Sequence[str]) -> List[Dict[str, str]]:
        indexed = [{"id": i, "src": s} for i, s in enumerate(srcs)]
        return [
            {
                "role": "system",
                "content": (
                    f"You are a professional {self.src_lang}-to-{self.tgt_lang} translator. "
                    f"Translate each item in the input JSON array into natural, accurate {self.tgt_lang}. "
                    f'Return ONLY a valid JSON array of {len(srcs)} strings in the exact same order, with no markdown or explanations.'
                ),
            },
            {"role": "user", "content": json.dumps(indexed, ensure_ascii=False)},
        ]

    def _call_once(self, messages: List[Dict[str, str]], n: int, max_tokens: Optional[int] = None) -> List[str]:
        self.rate_limiter.acquire()
        temp = 0.0 if n == 1 and self.temperature == 0.0 else max(0.2, self.temperature) if n > 1 else self.temperature
        tok_limit = max_tokens or self.max_tokens

        if self._sdk_client is not None:
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "n": n,
                "temperature": temp,
                "top_p": self.top_p,
                "max_tokens": tok_limit,
            }
            if self.reasoning_effort is not None:
                kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
            resp = self._sdk_client.chat.completions.create(**kwargs)
            return [(choice.message.content or "") for choice in resp.choices]

        url = f"{self.api_base}/chat/completions"
        body_obj: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "n": n,
            "temperature": temp,
            "top_p": self.top_p,
            "max_tokens": tok_limit,
        }
        if self.reasoning_effort is not None:
            body_obj["reasoning_effort"] = self.reasoning_effort

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        headers.update(self.extra_headers)
        req = urllib.request.Request(
            url,
            data=json.dumps(body_obj).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(choice["message"].get("content", "")) for choice in data.get("choices", [])]

    def _call_with_retry(self, messages: List[Dict[str, str]], n: int, max_tokens: Optional[int] = None) -> List[str]:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._call_once(messages, n=n, max_tokens=max_tokens)
            except (urllib.error.URLError, TimeoutError, Exception) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 16.0))
        raise RuntimeError(f"Teacher API call failed after {self.max_retries} retries: {last_err}") from last_err

    def generate(self, src: str, num_candidates: int = 1) -> List[str]:
        return self._call_with_retry(self._build_messages(src), n=num_candidates)

    def generate_batch(self, srcs: Sequence[str], num_candidates: int = 1) -> List[List[str]]:
        if len(srcs) <= 1:
            return [self.generate(s, num_candidates=num_candidates) for s in srcs]

        messages = self._build_batch_messages(srcs)
        batch_max_tokens = min(16384, self.max_tokens * len(srcs) + 128)
        raw_choices = self._call_with_retry(messages, n=num_candidates, max_tokens=batch_max_tokens)

        per_item: List[List[str]] = [[] for _ in srcs]
        parsed_any = False
        for raw in raw_choices:
            arr = _extract_json_array(raw)
            if arr is not None and len(arr) == len(srcs):
                parsed_any = True
                for i, item in enumerate(arr):
                    if isinstance(item, dict):
                        val = str(item.get("tgt") or item.get("translation") or item.get("text") or "")
                    else:
                        val = str(item)
                    per_item[i].append(val)

        # Fallback to per-sentence calls if batch JSON alignment failed
        if not parsed_any:
            return [self.generate(s, num_candidates=num_candidates) for s in srcs]
        return per_item


# Built-in realistic En->Zh dry-run corpus + simulated multi-candidate teacher outputs
_DRY_RUN_SAMPLES: List[Tuple[str, List[str]]] = [
    (
        "Neural machine translation models can run directly on edge CPUs after INT8 quantization.",
        [
            "神经机器翻译模型在经过INT8量化后可以直接在边缘CPU上运行。",
            "经过INT8量化后，神经机器翻译模型能够直接在边缘CPU上运行。",
            "神经机器翻译模型在INT8量化之后可以直接运行在边缘端CPU上。",
            "Translation: 神经机器翻译模型经INT8量化后可直接在边缘CPU上运行。",
            "机器翻译可以在电脑上跑。",
        ],
    ),
    (
        "Lexical shortlists restrict the decoder output projection to a small set of candidate tokens.",
        [
            "词汇短列表将解码器的输出投影限制在一小部分候选词元内。",
            "词汇短列表会把解码器输出投影限制为少量候选词元。",
            "通过词汇短列表，解码器的输出投影被限制在一小批候选词元中。",
            "词汇短列表词汇短列表词汇短列表词汇短列表词汇短列表。",
        ],
    ),
    (
        "Sequence-level knowledge distillation transfers the fluent output distribution of a large LLM teacher.",
        [
            "序列级知识蒸馏能够迁移大型语言模型教师流畅的输出分布。",
            "序列级知识蒸馏将大语言模型教师流畅的输出分布迁移给学生模型。",
            "序列级知识蒸馏可迁移大型语言模型教师的流畅输出分布。",
            "",
        ],
    ),
    (
        "Minimum Bayes Risk decoding selects the hypothesis with the highest expected utility across candidates.",
        [
            "最小贝叶斯风险解码会从候选中选择期望效用最高的译文假设。",
            "最小贝叶斯风险解码在候选译文中挑选期望效用最高的假设。",
            "最小贝叶斯风险解码选择在所有候选中期望效用最高的译文。",
            "Minimum Bayes Risk decoding selects the hypothesis with the highest expected utility across candidates.",
        ],
    ),
    (
        "Deep and thin encoders allocate most parameters to source representation rather than decoding.",
        [
            "深而窄的编码器将大部分参数分配给源端表征，而不是解码端。",
            "深且窄的编码器把绝大多数参数用于源语言表示，而非解码过程。",
            "深而窄的编码器把大部分参数投入源端表示，而不是解码器。",
            "深窄编码器。" + "这是一段极其冗长且毫无意义的幻觉文本填充内容" * 10,
        ],
    ),
    (
        "Please restart the service after updating the configuration file.",
        [
            "更新配置文件后请重启服务。",
            "请在更新配置文件后重新启动服务。",
            "更新配置文件之后，请重启该服务。",
            "好",
        ],
    ),
    (
        "The quarterly revenue grew by eighteen percent compared to the previous year.",
        [
            "本季度营收较去年同期增长了18%。",
            "该季度收入与前一年相比增长了百分之十八。",
            "本季度营收与去年相比增长了18%。",
            "季度营收增长了18%，比去年更高。",
        ],
    ),
    (
        "All candidates in this deliberately broken sample fail heuristic filters.",
        [
            "",
            "   !!!   ",
            "All candidates in this deliberately broken sample fail heuristic filters.",
            "重复测试重复测试重复测试重复测试重复测试重复测试",
        ],
    ),
]


class DryRunTeacher(BaseTeacher):
    """Offline simulated LLM teacher for CPU end-to-end verification (single & batched)."""

    def __init__(self, rate_limiter: Optional[RateLimiter] = None) -> None:
        self._lookup = {src: cands for src, cands in _DRY_RUN_SAMPLES}
        self.rate_limiter = rate_limiter or RateLimiter(0.0)
        self.batch_calls = 0

    def generate(self, src: str, num_candidates: int = 4) -> List[str]:
        self.rate_limiter.acquire()
        if src in self._lookup:
            pool = self._lookup[src]
            return pool[: max(1, min(num_candidates, len(pool)))]
        return [f"模拟译文({i + 1})：{src}" for i in range(max(1, num_candidates))]

    def generate_batch(self, srcs: Sequence[str], num_candidates: int = 4) -> List[List[str]]:
        self.rate_limiter.acquire()
        self.batch_calls += 1
        out: List[List[str]] = []
        for src in srcs:
            if src in self._lookup:
                pool = self._lookup[src]
                out.append(pool[: max(1, min(num_candidates, len(pool)))])
            else:
                out.append([f"模拟译文({i + 1})：{src}" for i in range(max(1, num_candidates))])
        return out


# ---------------------------------------------------------------------------
# 5. I/O Utilities (JSONL Checkpoint/Resume & TSV)
# ---------------------------------------------------------------------------

def load_source_samples(path: Optional[Path], input_format: str = "auto") -> List[SourceSample]:
    if path is None:
        return [SourceSample(sample_id=f"dry_{i:04d}", src=src) for i, (src, _) in enumerate(_DRY_RUN_SAMPLES)]

    fmt = input_format
    if fmt == "auto":
        fmt = "jsonl" if path.suffix.lower() in (".jsonl", ".json") else "tsv"

    samples: List[SourceSample] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            if fmt == "jsonl":
                obj = json.loads(line)
                src = str(obj.get("src") or obj.get("source") or obj.get("text") or "").strip()
                sid = str(obj.get("id") or obj.get("sample_id") or f"s_{idx:06d}")
                meta = {k: v for k, v in obj.items() if k not in ("src", "source", "text", "id", "sample_id")}
                if src:
                    samples.append(SourceSample(sample_id=sid, src=src, meta=meta))
            else:
                parts = line.split("\t")
                src = parts[0].strip()
                if src:
                    meta = {"orig_cols": parts[1:]} if len(parts) > 1 else {}
                    samples.append(SourceSample(sample_id=f"s_{idx:06d}", src=src, meta=meta))
    return samples


def load_existing_jsonl(path: Path) -> Dict[str, DistillRecord]:
    existing: Dict[str, DistillRecord] = {}
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec = DistillRecord(
                sample_id=str(obj["sample_id"]),
                src=str(obj["src"]),
                tgt=obj.get("tgt"),
                score=float(obj.get("score", 0.0)),
                num_raw_candidates=int(obj.get("num_raw_candidates", 0)),
                num_clean_candidates=int(obj.get("num_clean_candidates", 0)),
                rejected_reasons=list(obj.get("rejected_reasons", [])),
                all_scored=list(obj.get("all_scored", [])),
                meta=dict(obj.get("meta", {})),
            )
            existing[rec.sample_id] = rec
    return existing


def export_tsv(records: Sequence[DistillRecord], path: Path, include_score: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            if rec.tgt is None:
                continue
            src_field = rec.src.replace("\t", " ").replace("\n", " ")
            tgt_field = rec.tgt.replace("\t", " ").replace("\n", " ")
            if include_score:
                f.write(f"{src_field}\t{tgt_field}\t{rec.score:.4f}\n")
            else:
                f.write(f"{src_field}\t{tgt_field}\n")
            written += 1
    return written


def export_jsonl(records: Sequence[DistillRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 6. End-to-End Pipeline Orchestrator (Multi-Sentence Batch + Incremental Resume)
# ---------------------------------------------------------------------------

class DistillationPipeline:
    def __init__(
        self,
        teacher: BaseTeacher,
        cleaner: HeuristicFilter,
        reranker: CandidateReranker,
        num_candidates: int = 4,
        min_score: float = 0.0,
        concurrency: int = 4,
        batch_sentences: int = 1,
    ):
        self.teacher = teacher
        self.cleaner = cleaner
        self.reranker = reranker
        self.num_candidates = max(1, num_candidates)
        self.min_score = min_score
        self.concurrency = max(1, concurrency)
        self.batch_sentences = max(1, batch_sentences)

    def _score_and_wrap(self, sample: SourceSample, raw_candidates: Sequence[str]) -> DistillRecord:
        clean_candidates: List[str] = []
        rejected_reasons: List[str] = []

        for raw in raw_candidates:
            cleaned = self.cleaner.clean(raw)
            res = self.cleaner.check(sample.src, cleaned)
            if res.passed:
                clean_candidates.append(cleaned)
            else:
                rejected_reasons.append(res.reason or "unknown")

        if not clean_candidates:
            return DistillRecord(
                sample_id=sample.sample_id,
                src=sample.src,
                tgt=None,
                score=0.0,
                num_raw_candidates=len(raw_candidates),
                num_clean_candidates=0,
                rejected_reasons=rejected_reasons,
                meta=sample.meta,
            )

        scored = self.reranker.score_candidates(sample.src, clean_candidates)
        best = scored[0]
        if best.score < self.min_score:
            rejected_reasons.append("below_min_score")
            return DistillRecord(
                sample_id=sample.sample_id,
                src=sample.src,
                tgt=None,
                score=best.score,
                num_raw_candidates=len(raw_candidates),
                num_clean_candidates=len(clean_candidates),
                rejected_reasons=rejected_reasons,
                all_scored=[{"text": c.text, "score": round(c.score, 4), "detail": c.detail} for c in scored],
                meta=sample.meta,
            )

        return DistillRecord(
            sample_id=sample.sample_id,
            src=sample.src,
            tgt=best.text,
            score=best.score,
            num_raw_candidates=len(raw_candidates),
            num_clean_candidates=len(clean_candidates),
            rejected_reasons=rejected_reasons,
            all_scored=[{"text": c.text, "score": round(c.score, 4), "detail": c.detail} for c in scored],
            meta=sample.meta,
        )

    def _process_chunk(self, chunk: Sequence[SourceSample]) -> List[DistillRecord]:
        if len(chunk) == 1:
            raws = [self.teacher.generate(chunk[0].src, num_candidates=self.num_candidates)]
        else:
            raws = self.teacher.generate_batch([s.src for s in chunk], num_candidates=self.num_candidates)
        return [self._score_and_wrap(s, cands) for s, cands in zip(chunk, raws)]

    def run(
        self,
        samples: Sequence[SourceSample],
        checkpoint_jsonl: Optional[Path] = None,
        resume: bool = False,
    ) -> Tuple[List[DistillRecord], Dict[str, Any]]:
        t0 = time.perf_counter()
        completed_map: Dict[str, DistillRecord] = {}
        resumed_count = 0

        if resume and checkpoint_jsonl is not None and checkpoint_jsonl.exists():
            completed_map = load_existing_jsonl(checkpoint_jsonl)
            resumed_count = sum(1 for s in samples if s.sample_id in completed_map)

        pending = [s for s in samples if s.sample_id not in completed_map]
        chunks = [pending[i:i + self.batch_sentences] for i in range(0, len(pending), self.batch_sentences)]

        write_lock = threading.Lock()
        ckpt_fh = None
        if checkpoint_jsonl is not None:
            checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if (resume and checkpoint_jsonl.exists()) else "w"
            ckpt_fh = checkpoint_jsonl.open(mode, encoding="utf-8")

        def _persist(recs: Sequence[DistillRecord]) -> None:
            if ckpt_fh is None:
                return
            with write_lock:
                for r in recs:
                    ckpt_fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
                ckpt_fh.flush()

        try:
            if self.concurrency == 1 or len(chunks) <= 1:
                for chunk in chunks:
                    recs = self._process_chunk(chunk)
                    for r in recs:
                        completed_map[r.sample_id] = r
                    _persist(recs)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                    futures = [pool.submit(self._process_chunk, ch) for ch in chunks]
                    for fut in concurrent.futures.as_completed(futures):
                        recs = fut.result()
                        for r in recs:
                            completed_map[r.sample_id] = r
                        _persist(recs)
        finally:
            if ckpt_fh is not None:
                ckpt_fh.close()

        final_records = [completed_map[s.sample_id] for s in samples if s.sample_id in completed_map]
        elapsed = time.perf_counter() - t0

        reject_counter: Counter = Counter()
        total_raw = 0
        total_clean = 0
        kept_scores: List[float] = []
        for r in final_records:
            total_raw += r.num_raw_candidates
            total_clean += r.num_clean_candidates
            reject_counter.update(r.rejected_reasons)
            if r.tgt is not None:
                kept_scores.append(r.score)

        stats = {
            "total_samples": len(final_records),
            "resumed_samples": resumed_count,
            "newly_processed_samples": len(pending),
            "api_batches": len(chunks),
            "kept_samples": len(kept_scores),
            "dropped_samples": len(final_records) - len(kept_scores),
            "total_raw_candidates": total_raw,
            "total_clean_candidates": total_clean,
            "total_rejected_candidates": total_raw - total_clean,
            "rejection_breakdown": dict(reject_counter),
            "avg_selected_score": round(sum(kept_scores) / max(1, len(kept_scores)), 4),
            "elapsed_sec": round(elapsed, 4),
        }
        return final_records, stats


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

def build_reranker(args: argparse.Namespace) -> CandidateReranker:
    chrf_mbr = ChrFMBRReranker(char_order=args.chrf_order, beta=args.chrf_beta)
    if args.scorer == "chrf_mbr":
        return chrf_mbr
    comet = CometKiwiScorer(model_name=args.comet_model, gpus=args.comet_gpus)
    if args.scorer == "comet_kiwi":
        return comet
    return HybridMBRCometReranker(chrf_mbr, comet, qe_weight=args.qe_weight)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pan NMT Sequence-Level Knowledge Distillation Pipeline")
    p.add_argument("--input", type=Path, default=None, help="Input JSONL or TSV file of source sentences")
    p.add_argument("--input_format", choices=["auto", "jsonl", "tsv"], default="auto")
    p.add_argument("--output_tsv", type=Path, default=Path("distilled_train.tsv"), help="Output parallel TSV path")
    p.add_argument("--output_jsonl", type=Path, default=None, help="Detailed JSONL audit & incremental checkpoint path")
    p.add_argument("--resume", action="store_true", help="Resume from existing --output_jsonl checkpoint")
    p.add_argument("--include_score_col", action="store_true", help="Append score as 3rd column in output TSV")

    # Teacher API options
    p.add_argument("--dry_run", action="store_true", help="Offline CPU simulation mode without external LLM API")
    p.add_argument("--api_base", type=str, default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    p.add_argument("--api_key", type=str, default=None)
    p.add_argument("--model", type=str, default="glm-5.3-flash")
    p.add_argument("--src_lang", type=str, default="English")
    p.add_argument("--tgt_lang", type=str, default="Chinese")
    p.add_argument("--num_candidates", type=int, default=4, help="Candidates per source for MBR reranking")
    p.add_argument("--batch_sentences", type=int, default=1, help="Pack N source sentences into one JSON API request")
    p.add_argument("--reasoning_effort", choices=["none", "low", "medium", "high", "max"], default="none", help="Optional reasoning_effort for thinking models (e.g. low for GLM-5.3-Flash)")
    p.add_argument("--extra_header", action="append", default=[], help="Extra HTTP header 'Key: Value' (repeatable, e.g. x-opencode-session)")
    p.add_argument("--rpm", type=float, default=0.0, help="Max requests per minute across workers (0 = unlimited)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--concurrency", type=int, default=4)

    # Filter & Reranker options
    p.add_argument("--min_len_ratio", type=float, default=0.35)
    p.add_argument("--max_len_ratio", type=float, default=2.8)
    p.add_argument("--scorer", choices=["chrf_mbr", "comet_kiwi", "hybrid"], default="chrf_mbr")
    p.add_argument("--chrf_order", type=int, default=6)
    p.add_argument("--chrf_beta", type=float, default=2.0)
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-cometkiwi-da")
    p.add_argument("--comet_gpus", type=int, default=0)
    p.add_argument("--qe_weight", type=float, default=0.6)
    p.add_argument("--min_score", type=float, default=0.0)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    extra_headers = parse_extra_headers(args.extra_header)
    limiter = RateLimiter(args.rpm)

    if args.dry_run:
        samples = load_source_samples(args.input, args.input_format)
        teacher: BaseTeacher = DryRunTeacher(rate_limiter=limiter)
        mode_label = "DRY-RUN (offline simulated LLM teacher)"
    else:
        if args.input is None:
            print("Error: --input is required when not running in --dry_run mode.", file=sys.stderr)
            return 2
        samples = load_source_samples(args.input, args.input_format)
        teacher = OpenAICompatibleTeacher(
            api_base=args.api_base,
            model=args.model,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            api_key=args.api_key,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            extra_headers=extra_headers,
            rate_limiter=limiter,
        )
        mode_label = f"LIVE API ({args.api_base} | model={args.model})"

    cleaner = HeuristicFilter(
        FilterConfig(min_len_ratio=args.min_len_ratio, max_len_ratio=args.max_len_ratio)
    )
    reranker = build_reranker(args)

    pipeline = DistillationPipeline(
        teacher=teacher,
        cleaner=cleaner,
        reranker=reranker,
        num_candidates=args.num_candidates,
        min_score=args.min_score,
        concurrency=args.concurrency,
        batch_sentences=args.batch_sentences,
    )

    records, stats = pipeline.run(samples, checkpoint_jsonl=args.output_jsonl, resume=args.resume)
    written = export_tsv(records, args.output_tsv, include_score=args.include_score_col)

    print(f"=== Pan Distillation Pipeline [{mode_label}] ===")
    print(
        f"Config          : scorer={args.scorer}, num_candidates={args.num_candidates}, "
        f"batch_sentences={args.batch_sentences}, concurrency={args.concurrency}, "
        f"rpm={args.rpm}, reasoning_effort={args.reasoning_effort}"
    )
    print(
        f"Progress        : total={stats['total_samples']}, resumed={stats['resumed_samples']}, "
        f"new={stats['newly_processed_samples']} (api_batches={stats['api_batches']})"
    )
    print(f"Samples         : {stats['kept_samples']}/{stats['total_samples']} kept ({stats['dropped_samples']} dropped)")
    print(f"Candidates      : {stats['total_clean_candidates']}/{stats['total_raw_candidates']} passed filter")
    print(f"Filter Rejects  : {json.dumps(stats['rejection_breakdown'], ensure_ascii=False)}")
    print(f"Avg MBR Score   : {stats['avg_selected_score']:.4f} | Elapsed: {stats['elapsed_sec']:.4f}s")
    print(f"Exported TSV    : {args.output_tsv} ({written} pairs)")
    if args.output_jsonl is not None:
        print(f"Checkpoint JSONL: {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
