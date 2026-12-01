# Runnable: Benchmark your Malay model on MalayMMLU — the honest way

Copy-paste companion for Lesson 8. Run it on any model you trained with the tutorial
notebook (or any Malay chat model). Two metrics, one split, zero leakage.

**Why two metrics:** a benchmark question has two failure modes — the model doesn't
KNOW the answer, or it knows but can't SAY it in the exam's format. One number conflates
them. We measure both.

## Step 0 — get the frozen eval split (one download)

```python
from huggingface_hub import hf_hub_download
eval_file = hf_hub_download('khursani8/malay-corpus-1gb', 'mmlu_eval_stratified_2009.json',
                            repo_type='dataset', local_dir='/content/eval')
import json
items = json.load(open(eval_file))          # 2,009 held-out Malay MCQs
print(len(items), items[0]['prompt'][:80], '->', items[0]['answer'])
```

This split is **frozen and stratified** (category × level): every subject is
proportionally represented, train/eval are disjoint by construction, and the reserve
(19,193 items) is untouched. If you build DPO/SFT pairs from MalayMMLU yourself, use a
DIFFERENT slice — and label your eval "style-aligned" (see Step 4).

## Step 1 — load your model

```python
import sys, torch; sys.path.insert(0, '/content')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

tok = AutoTokenizer.from_pretrained('/content/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{SAVE}/pretrain_ms_768.pth', map_location='cpu'))  # your weights
model = model.cuda().eval()

def ask(prompt):
    msgs = [{"role": "user", "content": prompt + "\nJawab dengan huruf pilihan sahaja (contoh: A)."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.cuda()
    o = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12,
                       temperature=0.1, do_sample=True, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)
```

## Step 2 — metric 1: letter-compliance (can it behave like an exam?)

```python
import re
correct = total = 0
for item in items[:500]:                     # 500 = ~5 min on T4; full 2,009 for finals
    gold = item['answer'].split('.', 1)[0].strip().upper()      # 'B'
    m = re.search(r'\b([A-D])\b', ask(item['prompt']).upper())
    correct += (m.group(1) if m else '?') == gold; total += 1
print(f"letter-compliance: {100*correct/total:.2f}% ({correct}/{total})   [random ≈ 25-30%]")
```

## Step 3 — metric 2: knowledge-containment (does it SAY the right thing?)

```python
correct = total = 0
for item in items[:500]:
    gold_text = item['answer'].split('.', 1)[-1].strip().lower()   # 'sifer (cipher)'
    correct += gold_text[:40] in ask(item['prompt']).lower(); total += 1
print(f"knowledge-containment: {100*correct/total:.2f}% ({correct}/{total})   [no random floor]")
```

## Step 4 — read your two numbers honestly

Reference points from the author's 65M model (same split, 1,500 items):

| model | letter | containment |
|---|---|---|
| base (pretrain only) | 6.33% | 1.27% |
| + chat SFT | 1.07% | 3.33% |
| + DPO | 0.93% | 3.60% |

What to expect and what it means:
- **Tiny models score far below random on letters** — that's a FORMAT failure, not
  (only) a knowledge failure. Chat-trained models answer in prose; they were never
  taught exam format.
- **The two metrics can point in opposite directions** (the crossing above). Report
  both, or you're choosing a ruler that flatters you.
- **If you trained on any MalayMMLU items** (DPO pairs, SFT), your eval is
  style-aligned: still useful as same-distribution generalization, NOT as an
  independent score. Label it.
- Want to fix the letter score? That's format data, not more chat data — fine-tune on
  exam-formatted examples specifically (the `lora_exam` trick).

## What you just learned to do
- benchmark with a frozen stratified split (reusable for any dataset with labels)
- separate format-compliance from knowledge in one pass
- label style-aligned evals before anyone else catches it
