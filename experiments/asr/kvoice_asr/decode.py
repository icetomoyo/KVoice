"""CTC greedy decoding reference (exact mirror for pure-JS `@kvoice/runtime` ASR plugin)."""

from __future__ import annotations

import numpy as np

from .tokenizer import BilingualCtcTokenizer


def ctc_greedy_collapse(token_ids: np.ndarray | list[int], blank_id: int = 0) -> list[int]:
    """Standard CTC collapse: merge consecutive duplicates, then drop blank_id."""
    collapsed: list[int] = []
    prev = -1
    for raw in token_ids:
        tid = int(raw)
        if tid != prev:
            if tid != blank_id:
                collapsed.append(tid)
            prev = tid
    return collapsed


def greedy_decode_logits(
    logits_or_logprobs: np.ndarray,
    tokenizer: BilingualCtcTokenizer,
    lengths: np.ndarray | list[int] | None = None,
) -> list[str]:
    """Decode `(B, T, V)` logits or log-probs via greedy argmax + CTC collapse."""
    arr = np.asarray(logits_or_logprobs)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    pred_ids = np.argmax(arr, axis=-1)  # (B, T)
    results: list[str] = []
    for b in range(pred_ids.shape[0]):
        t_len = int(lengths[b]) if lengths is not None else pred_ids.shape[1]
        ids = ctc_greedy_collapse(pred_ids[b, :t_len], blank_id=tokenizer.blank_id)
        results.append(tokenizer.decode_ids(ids))
    return results
