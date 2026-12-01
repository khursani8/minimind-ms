# POSTS.md — the 8-lesson curriculum index

Format: one lesson = one skill + one evidence-from-our-run + one exercise + one checkpoint.
Narrative = connective tissue, not the product. The reader's deliverable: a replicable
recipe for training a tiny LLM for THEIR language on a gaming GPU (Malay = worked example).

Spine: `colab/minimind_ms_colab.ipynb` (public) + `khursani8/malay-corpus-1gb` + `lalarevo/malay-tokenizer-8192`.

---

## L0 — The Map (series opener) — STATUS: skeleton needed
- Skill: what a from-scratch pipeline is; what each stage builds; what it costs
- Evidence: the 6-stage table (NOTES Stage 0/2); RM3/night budget (JOURNEY)
- Exercise: run the notebook's Setup cell on free Colab
- Checkpoint: "I can name the 6 stages and what each one buys"
- Money shot: 65M params vs GPT-3 (1/2700th) — still exhibits every behavior

## L1 — Tokenizer: compression is budget — STATUS: draft exists (01-...md), add exercise section
- Skill: BPE, byte-fallback, fertility, vocab-size tradeoff (embedding budget)
- Evidence: fertility table; 13-vs-44 sentence (Stage 2)
- Exercise: **runnable/01-tokenizer-fertility.md** (60s, no GPU — encode your own text both ways)
- Checkpoint: "why the zh/en tokenizer pays 1.92× tax on Malay"
- Money shot: token-split diff image

## L2 — Data: garbage in, garbage out — STATUS: skeleton needed
- Skill: corpus audit — schema, language, political-poison scan, faithfulness checks
- Evidence: Stage 8 (78% of own SFT file mismatched; astroawani 60% flagged — with the first-scanner-was-wrong honesty)
- Exercise: **runnable/02-poison-scan.md** (word-boundary scan + the two traps we hit)
- Checkpoint: "never train on a file I haven't interrogated"
- Money shot: the 60% bar chart by source

## L3 — Preflight: prove the wiring before the GPU — STATUS: skeleton needed
- Skill: batch validation + ln(vocab) initial-loss ritual; why models fail silently
- Evidence: preflight PASS output; minimind's merge-less tokenizer bug story
- Exercise: run the preflight check on the notebook's first batch
- Checkpoint: "I know WHEN my pipeline is right, not just that loss went down"

## L4 — Pretrain: reading the curve — STATUS: skeleton needed
- Skill: loss as surprise; scaling laws (Chinchilla 20 t/p + overtraining regime); what flattening means
- Evidence: pilot 9.14→3.26 vs finale →2.69; projection made & landed (Stage 7)
- Exercise: plot the loss from the notebook run; predict final loss BEFORE finishing (registered prediction!)
- Checkpoint: "I can say why 2.5B tokens and not 5B for 65M params"
- Money shot: the live loss fall + GPU graph

## L5 — The physics: what pretraining builds — STATUS: skeleton needed
- Skill: 2 bits/param × Chinchilla bridge = "16 MB of Malaysia"; induction heads; embedding geometry
- Evidence: embedding telescope (mahkamah→hakim/peguam); induction partial; facts battery base=1/20 (Stage 7/9)
- Exercise: nearest-neighbors script on any word in the vocab
- Checkpoint: "pretraining stores knowledge; it doesn't answer questions — and why that's by design"

## L6 — SFT: manners without facts — STATUS: skeleton needed
- Skill: loss masking (only assistant spans), twin-demo methodology, honest ablation (Q15: 10× data bought +1)
- Evidence: twin 6.65 vs 1.90; facts battery 1/20→5/20→6/20 (Stage 8/9)
- Exercise: rerun the twin demo (2 short runs) on Colab
- Checkpoint: "I can predict what SFT will and won't fix"
- Money shot: the 4-way reel

## L7 — Hygiene: audits, leakage, splits — STATUS: skeleton needed
- Skill: train/eval disjointness vs style-alignment; stratified frozen splits; the deeper contamination question
- Evidence: 0/578 overlap verification + "teaching to the test" labeling (Stage 10b/10c)
- Exercise: **runnable/07-leakage-check.md** (overlap check + stratified frozen split builder)
- Checkpoint: "disjoint ids is table stakes; question the shared style too"

## L8 — Ship it: the report card — STATUS: skeleton needed (MalayMMLU numbers landing)
- Skill: two-metric eval (format-compliance vs knowledge-containment); eval hygiene
- Evidence: MalayMMLU battery (running); facts battery as independent measure
- Exercise: **runnable/08-benchmark-malaymmlu.md** (two-metric benchmark, ~5 min on T4)
- Checkpoint: "my model has a report card with labeled caveats"

## PART 2 (teasers)
- DPO (pairs from ground-truth judging) · GRPO · Q14 scale-up · Q-queue experiments (case-fold, digit-split, dedup, Muon, Liger)

## Editorial notes
- Voice: first person, honest-negative results get equal billing (Q15 = +1, not significant — say it)
- Every lesson links: NOTES stage(s) + artifact file(s) + notebook cell + public repo
- Reusable-by-any-language angle: the audits/checklists/tools are language-agnostic — Malay is the worked example
- Suggested publish order: L0 → L8 (tutorial-as-lesson actually first?) → L1 → L2 → L3-L5 → L6-L8
