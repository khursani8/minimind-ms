# Runnable: Measure a tokenizer's fertility on YOUR text (Lesson 1)

Fertility = chars per token. It's the cheapest multiplier in the pipeline: same GPU
hours, same model — a better tokenizer means more real text per token. Run this on any
text you care about before training on it.

## Step 1 — load two tokenizers (60 seconds, no GPU)

```python
from transformers import AutoTokenizer
ours = AutoTokenizer.from_pretrained('lalarevo/malay-tokenizer-8192')   # Malay BPE
stock = AutoTokenizer.from_pretrained('gpt2')                            # any other for contrast
```

## Step 2 — measure on YOUR text

```python
text = open('your_text.txt', encoding='utf-8').read()[:500_000]   # any Malay/your-language text
for name, tok in [('ours', ours), ('stock', stock)]:
    n = len(tok(text, add_special_tokens=False).input_ids)
    print(f"{name:6s} {n:>9,} tokens | fertility {len(text)/n:.2f} chars/token")
```

## Step 3 — see the token splits (the visual that sells it)

```python
s = "Perdana Menteri Malaysia berkata ekonomi negara dijangka berkembang pada tahun ini."
for name, tok in [('ours', ours), ('stock', stock)]:
    toks = tok.tokenize(s)
    print(f"{name} ({len(toks)} tokens):", toks)
```

Reference (author's run, Malay): malay-8192 → **13 tokens / 3.50 c/t**;
zh/en stock tokenizer → **44 tokens / 1.82 c/t**. A 1.9× token tax = training half a
model for the same GPU-hours. (gpt2 will land in between — English BPE handles Malay
suboptimally but better than a zh-tuned vocab.)

## What to check before trusting any tokenizer
1. **Round-trip**: `tok.decode(tok.encode(s)) == s` on 100 random text samples — silent
   corruption is the default failure mode.
2. **Specials identity**: `tok.bos_token, tok.eos_token, tok.pad_token` are what your
   trainer expects.
3. **Vocab-size budget**: embedding params = vocab × hidden. At hidden=768, jumping
   8192→16384 vocab costs +6.3M params — only worth it if fertility improves more than
   the params cost (plot fertility vs vocab size, pick the knee).
