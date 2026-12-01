# Runnable: Train/eval leakage check + stratified split (Lesson 7)

Two questions before any benchmark number: (1) do any eval items appear in training
data (classic leakage), and (2) did you TRAIN on the same benchmark's other items
(style-alignment — the subtler leak)? This is the verifier that runs on any split.

## Step 1 — the mechanical overlap check (must be 0)

```python
import json
train_prompts = {json.dumps(c)[:200] for line in open('train.jsonl')
                 for c in [json.loads(line)]}          # adapt to your schema
# robust version: match on the item's unique key or normalized prompt prefix
train_ids = {json.loads(line)['id'] for line in open('train.jsonl')}
eval_items = json.load(open('eval_items.json'))
leak = sum(1 for x in eval_items if x['id'] in train_ids)
print(f"overlap: {leak}/{len(eval_items)}  ->  {'CLEAN' if leak == 0 else 'LEAKAGE — fix before claiming anything'}")
```

## Step 2 — the deeper question: style-alignment

If your training data came from the SAME benchmark (other items, other splits), your
held-out score measures same-distribution generalization, NOT independent benchmark
performance. That's still useful — but label it: *"trained on same-benchmark items"*.
An untouched model (never trained on the benchmark) is your independent reference.

## Step 3 — build a stratified frozen split (disjoint by construction)

```python
import json, random, collections
random.seed(7)
items = json.load(open('benchmark.json'))               # needs a domain/subject label
groups = collections.defaultdict(list)
for x in items: groups[(x['category'], x['level'])].append(x)

train_slice, eval_set = [], []
TRAIN_N, EVAL_N = 3000, 2000
total = sum(len(v) for v in groups.values())
for k in sorted(groups):
    g = groups[k]
    tr = min(len(g), round(TRAIN_N * len(g) / total) + 1)   # +1: every group covered
    ev = min(len(g) - tr, round(EVAL_N * len(g) / total) + 1)
    if ev == 0 and len(g) - tr >= 1: ev = 1                 # every group in BOTH sides
    train_slice.extend(g[:tr]); eval_set.extend(g[tr:tr + ev])
random.shuffle(train_slice); random.shuffle(eval_set)
assert not ({x['id'] for x in train_slice} & {x['id'] for x in eval_set})  # assert your own split
json.dump({'train_ids': sorted(x['id'] for x in train_slice),
           'eval_ids': sorted(x['id'] for x in eval_set)}, open('split.json', 'w'))
```

Why stratified: a random slice of 60+ uneven subjects can starve rare domains on
either side. Per-group allocation guarantees proportional coverage — and disjointness
by construction, no post-hoc patching.

**Freeze it**: write the split to a file, version it, reference it from every script.
The split IS part of your experiment config — never re-shuffle silently.

Reference: this exact procedure produced our MalayMMLU split (3,011 train / 2,009
eval / 19,193 reserve, category-proportional) — with one overlap bug caught by the
assert on the first draft. Asserts are design.
