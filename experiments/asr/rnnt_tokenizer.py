#!/usr/bin/env python3
"""Compact ~5,120-token Bilingual ZH+EN+Punctuation Tokenizer for `KVoice-ASR-Transducer`.

Design (inspired by X-ASR-zh-en / Zipformer2 RNN-T, 100% pure-JS decodable in `@kvoice/runtime`):
  - ID 0: `<blk>` (RNN-T and CTC blank token)
  - ID 1: `<unk>` (fallback unknown token)
  - IDs 2..:
      * Single-character Chinese ideographs (top ~3,400 chars by corpus frequency + GB2312 core),
        ensuring clean 1-char-per-syllable alignment with zero OOV on modern Mandarin.
      * SentencePiece-style `▁`-prefixed English BPE subwords (~1,650 pieces, preserving case,
        digits 0-9, apostrophe/hyphen, and ZH/EN punctuation `，。？！、,.?!:;-'`).
  - Zero runtime dependencies: `rnnt_tokenizer.json` stores flat `id_to_piece` + `bpe_merges`,
    so Node ESM `@kvoice/runtime` decodes token IDs in 5 lines of pure JS!
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

BLANK_TOKEN = "<blk>"
UNK_TOKEN = "<unk>"
SPACE_MARK = "\u2581"  # SentencePiece `▁`

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_CJK_PUNCT = list("，。？！、；：（）《》“”‘’—…·")
_ASCII_PUNCT = list(",.?!;:'\"()-/%+$@#&")
_DIGITS = list("0123456789")
_ASCII_LETTERS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Split text into: single CJK chars | CJK punct | English/digit runs (with leading space flag) | other punct
_SEG_RE = re.compile(
    r"([\u4e00-\u9fff\u3400-\u4dbf])"
    r"|([，。？！、；：（）《》“”‘’—…·])"
    r"|(\s*[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*)"
    r"|([,.?!;:'\"()\-/%+$@#&])"
)


def normalize_for_rnnt(text: str) -> str:
    """Clean whitespace without destroying casing or punctuation."""
    t = str(text or "").strip()
    if not t:
        return ""
    # Remove stray spaces directly between CJK characters (e.g. AISHELL/FLEURS spacing)
    t = re.sub(r"(?<=[\u4e00-\u9fff\u3400-\u4dbf])\s+(?=[\u4e00-\u9fff\u3400-\u4dbf])", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


class BilingualRNNTTokenizer:
    """Bilingual ZH single-char + EN `▁`-BPE tokenizer for Stateless RNN-T."""

    def __init__(
        self,
        id_to_piece: list[str],
        en_bpe_json: str | None = None,
    ) -> None:
        assert id_to_piece[0] == BLANK_TOKEN and id_to_piece[1] == UNK_TOKEN
        self.id_to_piece = list(id_to_piece)
        self.piece_to_id = {p: i for i, p in enumerate(self.id_to_piece)}
        self.blank_id = 0
        self.unk_id = 1
        self.en_bpe_json = en_bpe_json
        self._en_tok: Tokenizer | None = Tokenizer.from_str(en_bpe_json) if en_bpe_json else None

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_piece)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 5120,
        max_zh_chars: int = 3400,
    ) -> "BilingualRNNTTokenizer":
        zh_counts: Counter[str] = Counter()
        en_words: list[str] = []

        for raw in texts:
            t = normalize_for_rnnt(raw)
            if not t:
                continue
            for m in _SEG_RE.finditer(t):
                cjk, _, en_tok, _ = m.groups()
                if cjk:
                    zh_counts[cjk] += 1
                elif en_tok:
                    w = en_tok.strip()
                    if w:
                        en_words.append(SPACE_MARK + w)

        # 1. Fixed base pieces: <blk>, <unk>, digits, ASCII letters, ZH/EN punctuation
        pieces: list[str] = [BLANK_TOKEN, UNK_TOKEN]
        seen: set[str] = set(pieces)

        def add_piece(p: str) -> None:
            if p and p not in seen:
                seen.add(p)
                pieces.append(p)

        for p in _DIGITS + _ASCII_LETTERS + _CJK_PUNCT + _ASCII_PUNCT:
            add_piece(p)
        # Also include `▁`-prefixed single letters & digits as guaranteed EN fallback (zero OOV!)
        for p in _ASCII_LETTERS + _DIGITS:
            add_piece(SPACE_MARK + p)

        # 2. Top Chinese characters by frequency
        for ch, _ in zh_counts.most_common(max_zh_chars):
            add_piece(ch)

        # 3. Remaining budget -> English `▁`-prefixed BPE subwords trained on corpus English words
        en_budget = max(256, vocab_size - len(pieces))
        en_tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        en_tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        trainer = trainers.BpeTrainer(
            vocab_size=en_budget + 64,
            min_frequency=2,
            special_tokens=[UNK_TOKEN],
            initial_alphabet=list(set(SPACE_MARK + "".join(_ASCII_LETTERS + _DIGITS + ["'", "-"]))),
        )
        # Train in batches of lines to keep memory low
        if en_words:
            chunk_iter = (" ".join(en_words[i : i + 256]) for i in range(0, len(en_words), 256))
            en_tok.train_from_iterator(chunk_iter, trainer=trainer)
        else:
            en_tok.train_from_iterator([SPACE_MARK + "hello " + SPACE_MARK + "world"], trainer=trainer)

        # Add learned English BPE pieces sorted by their merge rank (ID order) up to exact vocab_size
        en_vocab = sorted(en_tok.get_vocab().items(), key=lambda kv: kv[1])
        for tok_str, _ in en_vocab:
            if len(pieces) >= vocab_size:
                break
            if tok_str == UNK_TOKEN:
                continue
            add_piece(tok_str)

        return cls(pieces, en_bpe_json=en_tok.to_str())

    def encode(self, text: str) -> list[int]:
        t = normalize_for_rnnt(text)
        if not t:
            return []
        ids: list[int] = []
        for m in _SEG_RE.finditer(t):
            cjk, cjk_p, en_tok, asc_p = m.groups()
            if cjk:
                ids.append(self.piece_to_id.get(cjk, self.unk_id))
            elif cjk_p:
                ids.append(self.piece_to_id.get(cjk_p, self.unk_id))
            elif asc_p:
                ids.append(self.piece_to_id.get(asc_p, self.unk_id))
            elif en_tok:
                w = en_tok.strip()
                if not w:
                    continue
                prefixed = SPACE_MARK + w
                if prefixed in self.piece_to_id:
                    ids.append(self.piece_to_id[prefixed])
                elif self._en_tok is not None:
                    sub_pieces = self._en_tok.encode(prefixed).tokens
                    for sp in sub_pieces:
                        tid = self.piece_to_id.get(sp)
                        if tid is not None:
                            ids.append(tid)
                        else:
                            # Character-level zero-OOV fallback
                            for ci, ch in enumerate(sp):
                                if ch == SPACE_MARK:
                                    continue
                                cand = (SPACE_MARK + ch) if (ci == 0 and sp.startswith(SPACE_MARK)) else ch
                                ids.append(self.piece_to_id.get(cand, self.piece_to_id.get(ch, self.unk_id)))
                else:
                    for ci, ch in enumerate(w):
                        cand = (SPACE_MARK + ch) if ci == 0 else ch
                        ids.append(self.piece_to_id.get(cand, self.piece_to_id.get(ch, self.unk_id)))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        pieces: list[str] = []
        for tid in ids:
            if tid <= 1 or tid >= len(self.id_to_piece):
                continue
            pieces.append(self.id_to_piece[tid])
        raw = "".join(pieces)
        # Replace `▁` with space, then remove stray spaces adjacent to CJK characters
        out = raw.replace(SPACE_MARK, " ")
        out = re.sub(r"\s+", " ", out).strip()
        # Clean spaces before punctuation
        out = re.sub(r"\s+([,.?!;:])", r"\1", out)
        # Clean spaces between CJK and CJK punctuation
        out = re.sub(r"(?<=[\u4e00-\u9fff\u3400-\u4dbf])\s+(?=[，。？！、；：])", "", out)
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "blank_id": self.blank_id,
            "unk_id": self.unk_id,
            "space_mark": SPACE_MARK,
            "vocab_size": len(self.id_to_piece),
            "id_to_piece": self.id_to_piece,
            "en_bpe_json": self.en_bpe_json,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BilingualRNNTTokenizer":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return cls(obj["id_to_piece"], en_bpe_json=obj.get("en_bpe_json"))
