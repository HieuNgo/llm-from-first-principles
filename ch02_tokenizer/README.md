# ch02 — Byte-Pair Encoding Tokenizer

A dependency-free, byte-level BPE tokenizer in [`bpe.py`](bpe.py).

- **Base vocabulary:** the 256 single bytes, so any UTF-8 text round-trips with no
  unknown tokens.
- **Training:** repeatedly count adjacent symbol pairs, merge the most frequent into
  a new token, and record the merge. Stops at the target vocab size.
- **Encode/decode:** replay the learned merges in order; decode by concatenating the
  byte sequences each token id expands to.

Run it:

```bash
python ch02_tokenizer/bpe.py
```

It trains a tiny tokenizer on sample text and asserts an exact encode/decode
round-trip.

Next: wire this tokenizer into the data pipeline that feeds `ch05_pretraining`.
