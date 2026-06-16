# ch05 — Pretraining (planned)

Train the `ch04_gpt` model on a small public corpus.

- Cross-entropy next-token loss with the `ch02_tokenizer`
- Training loop: batching, gradient clipping, cosine LR schedule with warmup, AMP
- Evaluation: held-out loss and perplexity; periodic sampling to eyeball quality
- Checkpointing and resumption

Public datasets only (e.g., a small slice of an openly licensed text corpus).
