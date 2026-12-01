# minimind-ms 🇲🇾 — train a tiny Bahasa Malaysia LLM from scratch

A learn-by-doing tutorial: pretrain a 65M-parameter Malay language model
(tokenizer → pretraining → SFT), entirely on **free Google Colab**.

**➡️ [Open the notebook in Colab](https://colab.research.google.com/github/khursani8/minimind-ms/blob/main/colab/minimind_ms_colab.ipynb)**

## What you need
- A Google account (free Colab T4 is enough)
- ~4–6 h for one session (sessions die — the notebook resumes from Drive checkpoints)
- Nothing else: corpus and tokenizer download from HuggingFace

## Assets (all public)
- **Notebook**: `colab/minimind_ms_colab.ipynb` (self-contained; no repo cloning needed)
- **Corpus**: [khursani8/malay-corpus-1gb](https://huggingface.co/datasets/khursani8/malay-corpus-1gb) — 1 GB mixed Malay (89% mC4 + 11% Malaysian domain crawl), **plus the frozen stratified MalayMMLU eval split**
- **Tokenizer**: [lalarevo/malay-tokenizer-8192](https://huggingface.co/lalarevo/malay-tokenizer-8192) — 8192-vocab Malay BPE
- **Runnable exercises**: `runnable/` — 60-second, no-GPU checks (tokenizer fertility, political scan, leakage check, two-metric benchmark)
- **Curriculum**: `POSTS.md` — the 8-lesson series index

## Credits
Architecture & recipe: [minimind](https://github.com/jingyaogong/minimind) (Apache-2.0).
Data: mC4 (ODC-BY) + Malaysian public-sector crawl (Revolab). MalayMMLU for evaluation.
