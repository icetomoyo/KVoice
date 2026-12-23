"""Clean bilingual (ZH char + EN subword/char) CTC tokenizer with zero-dependency JSON format.

Why this design:
- Blank token is strictly index `0` (`<blank>`), matching PyTorch `nn.CTCLoss(blank=0)` and JS decoder.
- Chinese characters are tokenized per-character (high recall, natural code-switching).
- English/ASCII text is tokenized into compact BPE subwords (or character-level fallback for tiny PoCs)
  marked with leading `▁` for word boundaries, so JS `@kvoice/runtime` can decode with ~15 lines of pure JS
  and ZERO SentencePiece native C++ runtime dependency!
"""

from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

BLANK_TOKEN = "<blank>"
UNK_TOKEN = "<unk>"
SPACE_MARKER = "\u2581"  # '▁'

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STRIP_PUNCT_RE = re.compile(r"[^\u4e00-\u9fff\u3400-\u4dbfa-z0-9'\s]+")


def normalize_transcript(text: str) -> str:
    """Normalize ASR training/eval transcript into clean lowercase ZH/EN spacing."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _STRIP_PUNCT_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_zh_en_segments(norm_text: str) -> list[tuple[str, str]]:
    """Split normalized text into ('zh', char) and ('en', word) tokens preserving order."""
    out: list[tuple[str, str]] = []
    i = 0
    n = len(norm_text)
    while i < n:
        ch = norm_text[i]
        if ch.isspace():
            i += 1
            continue
        if _CJK_CHAR_RE.match(ch):
            out.append(("zh", ch))
            i += 1
            continue
        m = _ASCII_WORD_RE.match(norm_text, i)
        if m:
            out.append(("en", m.group(0)))
            i = m.end()
            continue
        i += 1
    return out


class BilingualCtcTokenizer:
    """Deterministic bilingual CTC tokenizer serialized as a single tiny `vocab.json`."""

    def __init__(self, tokens: list[str], en_merges: list[tuple[str, str]] | None = None):
        if not tokens or tokens[0] != BLANK_TOKEN:
            raise ValueError(f"Token 0 must be {BLANK_TOKEN}")
        self.tokens = list(tokens)
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.tokens)}
        self.blank_id = 0
        self.unk_id = self.token_to_id.get(UNK_TOKEN, 1)
        self.en_merges = list(en_merges or [])
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.en_merges)}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        max_zh_chars: int = 4200,
        en_bpe_vocab_size: int = 1200,
        min_zh_freq: int = 1,
    ) -> "BilingualCtcTokenizer":
        """Build a compact bilingual CTC vocabulary purely from compliant training transcripts."""
        zh_counts: Counter[str] = Counter()
        en_word_counts: Counter[str] = Counter()

        for raw in texts:
            norm = normalize_transcript(raw)
            for kind, piece in _split_zh_en_segments(norm):
                if kind == "zh":
                    zh_counts[piece] += 1
                else:
                    en_word_counts[piece] += 1

        # 1. Base tokens: blank, unk, ASCII chars with and without word-start marker
        tokens: list[str] = [BLANK_TOKEN, UNK_TOKEN]
        base_ascii = list("abcdefghijklmnopqrstuvwxyz0123456789'")
        for ch in base_ascii:
            tokens.append(ch)
        for ch in base_ascii:
            tokens.append(SPACE_MARKER + ch)

        # 2. Pure-Python deterministic BPE merges for English words (zero external model file needed)
        # Represent each word as tuple of symbols starting with SPACE_MARKER + first_char
        vocab_words: dict[tuple[str, ...], int] = {}
        for w, freq in en_word_counts.items():
            if not w:
                continue
            syms = (SPACE_MARKER + w[0],) + tuple(w[1:])
            vocab_words[syms] = freq

        merges: list[tuple[str, str]] = []
        seen = set(tokens)
        target_merges = max(0, en_bpe_vocab_size - len(base_ascii) * 2)

        for _ in range(target_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for syms, freq in vocab_words.items():
                if len(syms) < 2:
                    continue
                for a, b in zip(syms, syms[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            merged_sym = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            if merged_sym not in seen:
                tokens.append(merged_sym)
                seen.add(merged_sym)

            # Apply merge to vocab_words
            new_vocab: dict[tuple[str, ...], int] = {}
            a0, b0 = best_pair
            for syms, freq in vocab_words.items():
                out_syms: list[str] = []
                i = 0
                L = len(syms)
                while i < L:
                    if i + 1 < L and syms[i] == a0 and syms[i + 1] == b0:
                        out_syms.append(merged_sym)
                        i += 2
                    else:
                        out_syms.append(syms[i])
                        i += 1
                new_vocab[tuple(out_syms)] = freq
            vocab_words = new_vocab

        # 3. Top CJK characters sorted by frequency
        for ch, freq in zh_counts.most_common(max_zh_chars):
            if freq < min_zh_freq:
                break
            if ch not in seen:
                tokens.append(ch)
                seen.add(ch)

        return cls(tokens=tokens, en_merges=merges)

    def _encode_en_word(self, word: str) -> list[int]:
        if not word:
            return []
        syms = [SPACE_MARKER + word[0], *word[1:]]
        if self._merge_ranks and len(syms) > 1:
            while len(syms) > 1:
                best_rank = None
                best_idx = -1
                for i in range(len(syms) - 1):
                    rank = self._merge_ranks.get((syms[i], syms[i + 1]))
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_idx = i
                if best_idx < 0:
                    break
                syms[best_idx : best_idx + 2] = [syms[best_idx] + syms[best_idx + 1]]
        return [self.token_to_id.get(s, self.unk_id) for s in syms]

    def encode(self, text: str) -> list[int]:
        norm = normalize_transcript(text)
        ids: list[int] = []
        for kind, piece in _split_zh_en_segments(norm):
            if kind == "zh":
                ids.append(self.token_to_id.get(piece, self.unk_id))
            else:
                ids.extend(self._encode_en_word(piece))
        return ids

    def decode_ids(self, ids: Iterable[int]) -> str:
        """Decode collapsed token IDs back to clean ZH/EN text with proper word spacing."""
        parts: list[str] = []
        prev_kind: str | None = None
        for idx in ids:
            if idx == self.blank_id or idx == self.unk_id or idx < 0 or idx >= len(self.tokens):
                continue
            tok = self.tokens[idx]
            if tok.startswith(SPACE_MARKER):
                word_part = tok[len(SPACE_MARKER) :]
                if parts:
                    parts.append(" ")
                parts.append(word_part)
                prev_kind = "en"
            elif _CJK_CHAR_RE.match(tok):
                if prev_kind == "en":
                    parts.append(" ")
                parts.append(tok)
                prev_kind = "zh"
            else:
                parts.append(tok)
                prev_kind = "en"
        return re.sub(r"\s+", " ", "".join(parts)).strip()

    def save(self, path: str | Path) -> None:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "kvoice-bilingual-ctc-v1",
            "blank_id": self.blank_id,
            "unk_id": self.unk_id,
            "space_marker": SPACE_MARKER,
            "vocab_size": len(self.tokens),
            "tokens": self.tokens,
            "en_merges": [list(p) for p in self.en_merges],
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BilingualCtcTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [tuple(p) for p in payload.get("en_merges", [])]
        return cls(tokens=payload["tokens"], en_merges=merges)
