# LLM from First Principles

A from-scratch implementation of a GPT-style language model and its post-training
stack, written in plain PyTorch while working through the core ideas one layer at a
time. The goal is understanding, not a wrapper: every component here is re-implemented
from a blank file, then checked against reference behavior.

Built in public. Public datasets only.

## Why

Most LLM tooling hides the mechanics behind a library call. This repo rebuilds the
pieces those calls abstract away: byte-pair tokenization, scaled dot-product and
multi-head attention, the GPT block, a pretraining loop, supervised fine-tuning, and
parameter-efficient and preference-based post-training. Each chapter is small, tested,
and runnable on a single GPU (or CPU for the small configs).

## Build spine

The chapter order follows Sebastian Raschka's *Build a Large Language Model (From
Scratch)*, used as a reference and answer key rather than a source to copy.

| Chapter | Topic | Status |
|---|---|---|
| `ch02_tokenizer` | Byte-pair encoding (train + encode/decode) | working |
| `ch03_attention` | Scaled dot-product + causal multi-head attention | working, tested |
| `ch04_gpt` | Token/positional embeddings, transformer block, GPT model | in progress |
| `ch05_pretraining` | Training loop, loss, sampling, checkpointing | planned |
| `ch06_finetuning` | Supervised fine-tuning on instruction data | planned |
| `ch07_posttraining` | LoRA / QLoRA, then preference optimization (DPO, GRPO) | planned |

## Quickstart

```bash
git clone https://github.com/HieuNgo/llm-from-first-principles.git
cd llm-from-first-principles
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# train a tiny BPE tokenizer and round-trip some text
python ch02_tokenizer/bpe.py

# run the attention module's tests
pytest ch03_attention/test_attention.py -q
```

## Layout

```
ch02_tokenizer/    BPE tokenizer, from scratch (no tokenizers library)
ch03_attention/    Attention mechanisms + tests
ch04_gpt/          GPT model assembly (in progress)
ch05_pretraining/  Pretraining loop (planned)
ch06_finetuning/   Supervised fine-tuning (planned)
ch07_posttraining/ LoRA/QLoRA + DPO/GRPO (planned)
```

Each chapter has its own `README.md` with notes on what it implements and why.

## Reference

Sebastian Raschka, *Build a Large Language Model (From Scratch)*
(github.com/rasbt/LLMs-from-scratch). Code here is re-implemented independently;
the book is the answer key, not the source.

## Author

Henry (Hieu) Ngo, PhD in Computer & Information Science.
[LinkedIn](https://www.linkedin.com/in/hieu-ngo-ml) ·
[Google Scholar](https://scholar.google.com/citations?user=NfCIh8gAAAAJ)

## License

MIT. See [LICENSE](LICENSE).
