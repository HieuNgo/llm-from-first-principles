# ch07 — Post-Training (planned)

The modern post-training stack, from scratch.

- **LoRA / QLoRA:** low-rank adapters on the attention and MLP projections; train a
  tiny fraction of parameters and compare against full fine-tuning.
- **Preference optimization:** implement DPO directly from the loss, then GRPO, on an
  open preference dataset. Track reward/accuracy and KL to the reference model.

The aim is to make the difference between SFT, LoRA, and preference-based methods
concrete by running all three on the same base model.
