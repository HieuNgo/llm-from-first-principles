"""Byte-pair encoding (BPE), from first principles.

A minimal, dependency-free BPE tokenizer: it trains a merge table from raw text,
then encodes/decodes by replaying those merges. This is the byte-level variant used
by GPT-style models, so any UTF-8 text round-trips exactly with no unknown tokens.

Not optimized for speed; optimized for being readable end to end.
"""

from __future__ import annotations

from collections import Counter


def _pair_counts(ids: list[int]) -> Counter:
    """Count adjacent symbol pairs in a sequence of token ids."""
    return Counter(zip(ids, ids[1:]))


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of ``pair`` in ``ids`` with ``new_id``."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-level BPE. Base vocabulary is the 256 single bytes; training appends
    merges up to ``vocab_size``."""

    def __init__(self) -> None:
        # merges: ordered (pair) -> new_id ; vocab: id -> bytes
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the byte base vocabulary)")
        ids = list(text.encode("utf-8"))
        n_merges = vocab_size - 256
        for m in range(n_merges):
            counts = _pair_counts(ids)
            if not counts:
                break
            pair = max(counts, key=counts.get)
            new_id = 256 + m
            ids = _merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(f"merge {m + 1}/{n_merges}: {pair} -> {new_id} ({self.vocab[new_id]!r})")

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        # Apply merges in the order they were learned.
        for pair, new_id in self.merges.items():
            ids = _merge(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")


if __name__ == "__main__":
    sample = (
        "the quick brown fox jumps over the lazy dog. "
        "the dog was not amused, but the fox kept jumping. " * 8
    )
    tok = BPETokenizer()
    tok.train(sample, vocab_size=320, verbose=False)

    text = "the quick fox"
    ids = tok.encode(text)
    restored = tok.decode(ids)
    print(f"vocab size : {len(tok.vocab)}")
    print(f"text       : {text!r}")
    print(f"encoded    : {ids}")
    print(f"decoded    : {restored!r}")
    assert restored == text, "round-trip failed"
    print("round-trip OK")
