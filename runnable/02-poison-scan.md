# Runnable: Political/content scan on a training corpus (Lesson 2)

Web corpora in politically active languages carry partisan content that a model will
faithfully learn. This scan found **60% of a Malaysian news source** flagged before it
trained anything. Run it on any jsonl before the GPU sees it.

## The scan (word-boundary regex — the traps are explained below)

```python
import json, re
PARTY = re.compile(r'\b(UMNO|PAS|PKR|DAP|Amanah|Bersatu|Gerakan|Barisan Nasional|Pakatan Harapan|Perikatan Nasional|MCA|MIC|Parti [A-Z][a-z]+)\b')
LEADER = re.compile(r'\b(Anwar Ibrahim|Najib|Muhyiddin|Mahathir|Hadi Awang|Zahid Hamidi|Lim Kit Siang|Guan Eng)\b')
ELECTION = re.compile(r'\b(PRU|PRN|pilihan raya|1MDB|manifesto)\b', re.IGNORECASE)
RACE = re.compile(r'\b(ketuanan|bangsa dan agama|penindasan(?: orang)? Melayu)\b', re.IGNORECASE)

def flagged(text):
    return PARTY.findall(text) + LEADER.findall(text) + ELECTION.findall(text) + RACE.findall(text)

src = 'your_corpus.jsonl'
kept, dropped, flags = [], 0, {}
for line in open(src, encoding='utf-8'):
    conv = json.loads(line)
    text = ' '.join(c.get('content', '') for c in conv.get('conversations', [{'content': conv.get('text','')}])),
    text = ' '.join(text) if isinstance(text, list) else str(text)
    hits = flagged(text)
    if hits:
        dropped += 1
        for h in hits: flags[str(h).lower()] = flags.get(str(h).lower(), 0) + 1
    else:
        kept.append(line)
print(f"kept {len(kept):,} / dropped {dropped:,} ({100*dropped/(len(kept)+dropped):.1f}%)")
print("top hits:", sorted(flags.items(), key=lambda x: -x[1])[:10])
open('your_corpus_clean.jsonl', 'w').writelines(kept)
```

## The two traps (we hit both — learn from them)

1. **NEVER use substring matching** (`'pas' in text`). Our first scan flagged 84% of an
   academic corpus because `pas` sits inside English words ("perhaps"), `dap` inside
   "adapt", and `Gerakan` is ALSO the ordinary Malay word for "movement" (a Chinese-
   history citation got flagged). Word boundaries (`\b...\b`) or you're measuring noise.
2. **Eyeball the flags before deleting.** Word boundaries still over-flag benign
   mentions (a journal article ABOUT elections isn't poison). For a tutorial corpus,
   dropping flagged rows is the conservative choice — note what you over-dropped.

## Decide your policy explicitly
- Tutorial/teaching corpus → drop flagged rows (conservative, defensible)
- Production corpus → domain review of the flagged set before dropping
- Either way: record the flag rate per source — a 60% news vs 1.7% gov-portal split
  tells you where the poison concentrates
