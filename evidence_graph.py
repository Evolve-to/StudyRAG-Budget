"""Answer-level evidence graph, official MLQA English normalization, and type-conflict rules.

Implements:
- Official MLQA v1 English answer normalization with empty-string EM protection.
- Multilingual numeric/year expectation conflict detection (Hindi + Chinese + plural English numerals).
- Directed span-provenance evidence graph with normalized-answer corroboration and
  RECONSIDER-style marked-sentence provenance extraction.
"""
from collections import Counter
import re
import string
import unicodedata

NUM_Q_RE = re.compile(
    r'किस वर्ष|किस साल|कितने|कितनी|कितना|कितनों'
    r'|哪一年|哪年|几年|多少|几个|几座|几名|几位|几项|几岁|几次|几国|几人|多大|多长|多高|多重'
)

NUM_A_RE = re.compile(
    r'\d|\b(?:'
    r'zero|one|two|three|four|five|six|seven|eight|nine|ten|'
    r'eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|'
    r'twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|'
    r'hundreds?|thousands?|millions?|billions?|trillions?|dozens?|scores?|half|quarter|single|double|triple'
    r')\b'
)


def normalize(s: str) -> str:
    """Official MLQA v1 English normalization: lowercase, strip ASCII/Unicode punctuation & articles."""
    s = ''.join(
        c for c in (s or '').lower()
        if c not in string.punctuation and not unicodedata.category(c).startswith('P')
    )
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def evaluate(text: str, refs: list) -> list:
    """Compute max exact match (EM) and token-level F1 across references; guard empty-string EM."""
    p = normalize(text)
    p_toks = p.split()

    def pair(ref: str):
        g = normalize(ref)
        g_toks = g.split()
        if not p and not g:
            return 0, 0.0
        hits = sum((Counter(p_toks) & Counter(g_toks)).values())
        em = int(bool(p) and p == g)
        f1 = 2.0 * hits / max(1, len(p_toks) + len(g_toks))
        return em, f1

    matches = [pair(r) for r in refs]
    return [max(z) for z in zip(*matches)] if matches else [0, 0.0]


def conflict(question: str, answer: str) -> int:
    """Flag explicit year/quantity questions whose candidate answer contains no numeric cue."""
    expects = bool(NUM_Q_RE.search(question or ''))
    has_num = bool(NUM_A_RE.search((answer or '').lower()))
    return int(expects and not has_num)


def extract_span_sentence(doc: str, lo: int, hi: int, window: int = 220) -> str:
    """Extract the local supporting sentence surrounding [lo:hi] with explicit [span] markers."""
    if not doc:
        return ''
    if hi <= lo or lo < 0 or hi > len(doc):
        return doc[:window].strip()
    left = doc.rfind('.', max(0, lo - window), lo)
    left = left + 1 if left != -1 else max(0, lo - window)
    right = doc.find('.', hi, min(len(doc), hi + window))
    right = right + 1 if right != -1 else min(len(doc), hi + window)
    return (doc[left:lo] + '[' + doc[lo:hi] + ']' + doc[hi:right]).strip()


def aggregate_passage_spans(doc: str, raw_spans: dict) -> dict:
    """Aggregate window-level spans into normalized answer nodes to avoid duplicate-mention collapse.

    Args:
        doc: Passage text.
        raw_spans: Dict mapping (lo, hi) -> max logit across sliding windows.
    Returns:
        Dict with best span offsets, raw_margin, distinct_margin, corroboration count, and entropy.
    """
    import numpy as np

    if not raw_spans:
        return dict(
            text='', lo=0, hi=0, logit=-20.0,
            raw_margin=0.0, distinct_margin=0.0, corroboration=0, entropy=0.0
        )

    sorted_spans = sorted(raw_spans.items(), key=lambda kv: -kv[1])
    (best_lo, best_hi), best_logit = sorted_spans[0]
    while best_lo < best_hi and doc[best_lo].isspace():
        best_lo += 1
    while best_hi > best_lo and doc[best_hi - 1].isspace():
        best_hi -= 1
    best_text = doc[best_lo:best_hi]
    best_norm = normalize(best_text)
    raw_margin = float(sorted_spans[0][1] - sorted_spans[1][1]) if len(sorted_spans) > 1 else 10.0

    # Group by normalized answer string; count non-overlapping mentions supporting the winning node
    by_norm = {}
    corrob_intervals = []
    for (lo, hi), sc in sorted_spans:
        nt = normalize(doc[lo:hi])
        if nt not in by_norm:
            by_norm[nt] = sc
        if nt == best_norm and sc >= best_logit - 3.0:
            if all(hi <= a0 or lo >= b0 for a0, b0 in corrob_intervals):
                corrob_intervals.append((lo, hi))

    distinct_scores = sorted(by_norm.values(), reverse=True)
    distinct_margin = float(distinct_scores[0] - distinct_scores[1]) if len(distinct_scores) > 1 else 10.0

    top_d = np.array(distinct_scores[:10], dtype=np.float64)
    top_d = top_d - top_d.max()
    probs = np.exp(top_d)
    probs = probs / probs.sum()
    entropy = float(-(probs * np.log(probs + 1e-12)).sum())

    return dict(
        text=best_text,
        lo=int(best_lo),
        hi=int(best_hi),
        logit=round(float(best_logit), 4),
        raw_margin=round(raw_margin, 4),
        distinct_margin=round(distinct_margin, 4),
        corroboration=len(corrob_intervals),
        entropy=round(entropy, 4),
    )


def build_evidence_graph(question: str, scores: list, docs: list, candidates: list) -> list:
    """Construct a verifiable directed evidence graph linking question, passages, and answer nodes."""
    edges = []
    for i, (sc, doc, cand) in enumerate(zip(scores, docs, candidates)):
        lo, hi = int(cand['lo']), int(cand['hi'])
        assert doc[lo:hi] == cand['text'], f'Provenance mismatch at doc {i}: {doc[lo:hi]!r} != {cand["text"]!r}'
        edges.append(['q', 'retrieved', f'd{i}', round(float(sc), 4)])
        edges.append([f'd{i}', 'contains', f'a{i}', lo, hi])
        edges.append([f'a{i}', 'type_conflict', conflict(question, cand['text'])])
        edges.append([f'a{i}', 'corroboration', int(cand.get('corroboration', 1))])
    if len(candidates) >= 2:
        p0 = normalize(candidates[0]['text'])
        for j in range(1, len(candidates)):
            pj = normalize(candidates[j]['text'])
            edges.append(['a0', 'same' if p0 == pj else 'different', f'a{j}'])
    return edges
