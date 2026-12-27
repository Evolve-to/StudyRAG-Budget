"""Recompute neural features from the published question IDs and official MLQA."""
import argparse
import json
from pathlib import Path
import numpy as np
from common import E, W
from evidence_graph import conflict, evaluate, normalize
from fresh import Encoder
from models_v3 import CrossEncoderVerifier, SQuAD2Reader
from prepare_v3 import corpus

SPLITS = ('dev_v3', 'test_v3', 'expanded_v3', 'blind_zhen_v3')


def extract(item, docs, scores, gold_index, reader, mini, bge):
    order = np.argsort(-scores)
    ids = order[:5]
    q, refs = item['q'], item['refs']
    candidates = [docs[j] for j in ids]
    answers = reader.read([(q, p) for p in candidates])
    mm, _ = mini.score_pairs([q]*5, candidates)
    bg = bge.score_pairs([q]*5, candidates)[0] if bge is not None else [None]*5
    local, _ = mini.score_local_sentences(q, candidates, answers)
    groups = {}
    for i, ans in enumerate(answers):
        text = ans.pop('text')
        ans.pop('lo')
        ans.pop('hi')
        normalized = normalize(text)
        ans.update(conflict=conflict(q, text), ce_mm=mm[i], ce_bge=bg[i],
                   ce_loc_mm=local[i], em_f1=evaluate(text, refs),
                   norm=groups.setdefault(normalized, len(groups)))
        if bge is None:
            del ans['ce_bge']
    if gold_index in ids:
        gold = answers[list(ids).index(gold_index)]['em_f1']
    else:
        gold = evaluate(reader.read([(q, docs[gold_index])])[0]['text'], refs)
    return dict(uid=item['uid'], scores=[round(float(scores[j]), 5) for j in ids],
                rank=int(np.flatnonzero(order == gold_index)[0])+1,
                cands=answers, gold_em_f1=gold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Smoke test: questions per split')
    parser.add_argument('--split', choices=SPLITS)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('limit must be positive')
    out = E / ('smoke_features' if args.limit else 'rebuilt')
    out.mkdir(exist_ok=True)
    enc = Encoder()
    reader = SQuAD2Reader()
    mini = CrossEncoderVerifier()
    bge = CrossEncoderVerifier('bgem3')
    for split in ([args.split] if args.split else SPLITS):
        pool, docs = corpus(split)
        titles = {t: j for j, t in enumerate(sorted({x['title'] for x in pool}))}
        index = {doc: j for j, doc in enumerate(docs)}
        # The prepared indexes are ordered exactly as the released test IDs.
        if split == 'dev_v3':
            vectors = enc.encode(['passage: '+d for d in docs])
        elif split == 'blind_zhen_v3':
            vectors = np.load(W/'blind_zhen_docs.npy')
        else:
            vectors = np.load(W/'docs.npy')
            if split == 'expanded_v3':
                vectors = np.vstack([vectors, enc.encode(['passage: '+d for d in docs[len(vectors):]])])
        selected = pool[:args.limit]
        scores = enc.encode(['query: '+x['q'] for x in selected]) @ vectors.T
        rows = []
        for i, item in enumerate(selected):
            row = extract(item, docs, scores[i], index[item['gold_doc']], reader, mini, bge)
            row['title_id'] = titles[item['title']]
            rows.append(row)
            if (i+1) % 100 == 0:
                print(split, i+1, flush=True)
        (out/(split+'.json')).write_text(json.dumps(rows, separators=(',', ':')), encoding='utf8')
        print(split, len(rows), 'R@1/2/5', [sum(r['rank'] <= k for r in rows) for k in (1,2,5)], flush=True)


if __name__ == '__main__':
    main()
