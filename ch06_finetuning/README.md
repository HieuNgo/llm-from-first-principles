# ch06 — Supervised Fine-Tuning (planned)

Adapt the pretrained model to follow instructions.

- Format an open instruction dataset into prompt/response pairs
- Loss masking so only response tokens contribute to the loss
- Train, then compare base vs fine-tuned outputs on held-out prompts

This is the bridge to `ch07_posttraining`, where the same base model is adapted with
parameter-efficient methods and preference optimization.
