"""Live GPU/CPU two-stage cross-lingual QA server for StudyRAG VoI-CEV (V3).

Strict two-step execution:
- `/start` runs ONLY bi-encoder retrieval (Top-5) + SQuAD-2.0 reader on passage 0 + Stage-1 VoI gate.
  It NEVER invokes the Cross-Encoder or reads passages 1..4.
- `/expand` is invoked on demand (or when VoI gate recommends escalation): it runs Top-5 Cross-Encoder
  reranking, reads ONLY the single highest-ranked supplementary passage d*, runs RECONSIDER local
  marked-sentence verification, and outputs the de-biased asymmetric arbitration verdict.
"""
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np

from common import E, W, load
from evidence_graph import build_evidence_graph, conflict, extract_span_sentence, normalize
from fresh import Encoder
from models_v3 import CrossEncoderVerifier, SQuAD2Reader
from run_v3_experiments import load_split
from voi_policy import VoICEVPolicy, pack_arrays


class LiveVoICEV:
    def __init__(self, load_bge: bool = False):
        self.enc = Encoder()
        self.reader = SQuAD2Reader()
        self.ces = {'mminilm': CrossEncoderVerifier('mminilm')}
        if load_bge:
            self.ces['bgem3'] = CrossEncoderVerifier('bgem3')

        # Load both retrieval corpora: hi->en (1,215 docs) and blind zh->en (1,579 docs)
        self.corpora = {
            'hi': dict(
                pool=load(W / 'pool.json'),
                docs=np.load(W / 'docs.npy'),
            ),
        }
        if (W / 'blind_zhen_pool.json').exists() and (W / 'blind_zhen_docs.npy').exists():
            self.corpora['zh'] = dict(
                pool=[
                    dict(id=x['uid'], title=x['title'], question=x['q'], passage=x['gold_doc'])
                    for x in load(W / 'blind_zhen_pool.json')
                ],
                docs=np.load(W / 'blind_zhen_docs.npy'),
            )

        # Fit frozen DEV policies strictly on hi->en dev (507 items)
        d_dev_mm, _ = load_split('dev_v3', 'ce_mm')
        self.policies = {
            'mminilm': VoICEVPolicy(d_dev_mm, use_ce=True, use_local_ce=True, top_k=5),
        }
        if load_bge:
            d_dev_bge, _ = load_split('dev_v3', 'ce_bge')
            self.policies['bgem3'] = VoICEVPolicy(d_dev_bge, use_ce=True, use_local_ce=False, top_k=5)

        self.jobs = OrderedDict()

    def _get_ce(self, name: str):
        if name not in self.ces:
            self.ces[name] = CrossEncoderVerifier(name)
            d_dev, _ = load_split('dev_v3', 'ce_bge' if name == 'bgem3' else 'ce_mm')
            self.policies[name] = VoICEVPolicy(d_dev, use_ce=True, use_local_ce=(name == 'mminilm'), top_k=5)
        return self.ces[name], self.policies[name]

    def _dummy_array(self, scores, cands, q):
        """Pack a single live sample into the exact array schema expected by VoICEVPolicy."""
        row_cands = []
        for c in cands:
            row_cands.append(dict(
                text=c['text'], norm=normalize(c['text']),
                logit=c['logit'], null_min=c['null_min'], ans_score=c['ans_score'],
                raw_margin=c['raw_margin'], distinct_margin=c['distinct_margin'],
                corroboration=c['corroboration'], entropy=c['entropy'],
                ce=c.get('ce', 0.0), ce_local=c.get('ce_local', 0.0),
                token_cost=c.get('token_cost', 200),
                conflict=conflict(q, c['text']), em_f1=[0, 0.0],
            ))
        while len(row_cands) < 5:
            row_cands.append(dict(row_cands[0]))
        return pack_arrays([dict(
            uid='live', title='live', q=q, scores=scores, rank=1,
            cands=row_cands, gold=dict(em_f1=[0, 0.0]),
        )])

    def start(self, q: str, lang: str = 'zh', ce_name: str = 'mminilm') -> dict:
        if lang not in self.corpora:
            raise ValueError('Unknown or unavailable corpus')
        _, pol = self._get_ce(ce_name)
        corpus = self.corpora[lang]

        t0 = time.perf_counter()
        scores_all = corpus['docs'] @ self.enc.encode(['query: ' + q])[0]
        ids = np.argsort(-scores_all)[:5]
        e5_ms = round(1000.0 * (time.perf_counter() - t0), 2)

        docs = [corpus['pool'][int(j)]['passage'] for j in ids]
        titles = [corpus['pool'][int(j)]['title'] for j in ids]
        top_scores = [round(float(scores_all[int(j)]), 5) for j in ids]

        t1 = time.perf_counter()
        first = self.reader.read([(q, docs[0])])[0]
        read1_ms = round(1000.0 * (time.perf_counter() - t1), 2)

        # Pre-read proxy token costs for passages 1..4 (tokenization only, zero neural inference!)
        proxy_toks = []
        for d_alt in docs[1:]:
            enc_p = self.reader.tok(q, d_alt, truncation='only_second', max_length=384, stride=128, return_overflowing_tokens=True)
            proxy_toks.append(sum(len(ids_w) for ids_w in enc_p['input_ids']))
        mean_proxy_cost = max(1, round(float(np.mean(proxy_toks))))

        arr = self._dummy_array(top_scores, [first], q)
        p_err, p_pool = pol.stage1_probs(arr)
        voi = float(p_err[0] * p_pool[0])
        density = voi / mean_proxy_cost
        recommend = bool(density >= pol.rho_star)

        edges = build_evidence_graph(q, top_scores[:1], docs[:1], [first])
        key = secrets.token_hex(12)
        self.jobs[key] = (q, lang, ce_name, docs, titles, top_scores, first)
        if len(self.jobs) > 64:
            self.jobs.popitem(last=False)

        return dict(
            id=key, lang=lang, ce_name=ce_name,
            device=self.reader.device,
            scores=top_scores, titles=titles,
            doc0=docs[0], title0=titles[0], span0=first,
            docs_preview=[d[:280] for d in docs],
            conflict0=conflict(q, first['text']),
            p_err=round(float(p_err[0]), 4),
            p_pool=round(float(p_pool[0]), 4),
            voi=round(voi, 4),
            proxy_cost=int(round(mean_proxy_cost)),
            density=float(density),
            rho_star=float(pol.rho_star),
            recommend_escalate=recommend,
            edges=edges,
            e5_ms=e5_ms, read1_ms=read1_ms, total_ms=round(e5_ms + read1_ms, 2),
        )

    def expand(self, key: str) -> dict:
        q, lang, ce_name, docs, titles, top_scores, first = self.jobs[key]
        ce, pol = self._get_ce(ce_name)

        t0 = time.perf_counter()
        ce_scores, ce_toks = ce.score_pairs([q] * 5, docs, max_length=512)
        ce_ms = round(1000.0 * (time.perf_counter() - t0), 2)

        alt_idx = 1 + int(np.argmax(ce_scores[1:]))
        t1 = time.perf_counter()
        second = self.reader.read([(q, docs[alt_idx])])[0]
        read2_ms = round(1000.0 * (time.perf_counter() - t1), 2)

        loc_ms = 0.0
        loc0 = loc1 = 0.0
        if pol.use_local_ce:
            t2 = time.perf_counter()
            loc_scores, _ = ce.score_local_sentences(q, [docs[0], docs[alt_idx]], [first, second])
            loc_ms = round(1000.0 * (time.perf_counter() - t2), 2)
            loc0, loc1 = loc_scores[0], loc_scores[1]

        # Build 5-slot array with real scores at 0 and alt_idx
        cands5 = [dict(first, ce=ce_scores[0], ce_local=loc0)]
        for j in range(1, 5):
            if j == alt_idx:
                cands5.append(dict(second, ce=ce_scores[j], ce_local=loc1))
            else:
                cands5.append(dict(first, ce=ce_scores[j], ce_local=0.0))

        arr = self._dummy_array(top_scores, cands5, q)
        alt_arr = np.array([alt_idx], dtype=np.int64)
        p_swap = float(pol.swap_probs(arr, alt_arr)[0])
        same = (normalize(first['text']) == normalize(second['text']))
        swap = (not same) and (p_swap > pol.tau)
        edges = build_evidence_graph(q, [top_scores[0], top_scores[alt_idx]], [docs[0], docs[alt_idx]], [first, second])

        return dict(
            alt_rank=alt_idx + 1, alt_title=titles[alt_idx], alt_doc=docs[alt_idx], span1=second,
            conflict1=conflict(q, second['text']),
            top5_table=[
                dict(
                    rank=j + 1, title=titles[j], e5=top_scores[j], ce=ce_scores[j],
                    picked=(j == alt_idx), doc=docs[j],
                )
                for j in range(5)
            ],
            local_sent0=extract_span_sentence(docs[0], first['lo'], first['hi']),
            local_sent1=extract_span_sentence(docs[alt_idx], second['lo'], second['hi']),
            ce_loc0=loc0, ce_loc1=loc1,
            p_swap=round(p_swap, 4), tau=round(pol.tau, 2),
            same=same, swap=swap,
            final_answer=(second if swap else first)['text'],
            edges=edges,
            ce_toks=ce_toks, ce_ms=ce_ms, read2_ms=read2_ms, loc_ms=loc_ms,
            total_expand_ms=round(ce_ms + read2_ms + loc_ms, 2),
        )

    def read_candidate(self, key: str, rank: int) -> dict:
        """On-demand interactive reading of any single Top-5 candidate passage (1-indexed)."""
        q, lang, ce_name, docs, titles, top_scores, first = self.jobs[key]
        idx = int(rank) - 1
        if idx < 0 or idx >= len(docs):
            raise IndexError('rank out of range')
        t0 = time.perf_counter()
        span = self.reader.read([(q, docs[idx])])[0]
        ms = round(1000.0 * (time.perf_counter() - t0), 2)
        return dict(
            rank=idx + 1, title=titles[idx], e5=top_scores[idx],
            doc=docs[idx], span=span,
            conflict=conflict(q, span['text']),
            local_sent=extract_span_sentence(docs[idx], span['lo'], span['hi']),
            read_ms=ms,
        )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlsplit(self.path)
        p = parse_qs(url.query)
        try:
            if url.path == '/':
                body = Path(__file__).with_name('live_v3.html').read_bytes()
                mime = 'text/html'
            else:
                if url.path == '/start':
                    q = p['q'][0].strip()
                    lang = p.get('lang', ['zh'])[0]
                    ce_name = p.get('ce', ['mminilm'])[0]
                    if not q or len(q) > 300:
                        raise ValueError('invalid query')
                    res = app.start(q, lang=lang, ce_name=ce_name)
                elif url.path == '/expand':
                    res = app.expand(p['id'][0])
                elif url.path == '/read_candidate':
                    res = app.read_candidate(p['id'][0], int(p.get('rank', ['1'])[0]))
                elif url.path == '/stats':
                    res = load(E / 'v3_summary.json')
                elif url.path == '/example':
                    lang = p.get('lang', ['zh'])[0]
                    idx = int(p.get('i', ['0'])[0])
                    item = app.corpora[lang]['pool'][idx]
                    res = dict(q=item['question'], title=item['title'], lang=lang, idx=idx)
                else:
                    return self.send_error(404)
                mime = 'application/json'
                body = json.dumps(res, ensure_ascii=False).encode('utf-8')
        except (KeyError, ValueError, IndexError):
            return self.send_error(400)
        self.send_response(200)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    port = parser.parse_args().port
    required = [W / f for f in ('model.onnx', 'tokenizer.json', 'pool.json', 'docs.npy',
                                'blind_zhen_pool.json', 'blind_zhen_docs.npy')]
    missing = [str(f) for f in required if not f.is_file()]
    if missing:
        raise SystemExit('Run python prepare_v3.py first. Missing: ' + ', '.join(missing))
    if not (E / 'v3_summary.json').exists():
        raise SystemExit('Run python run_v3_experiments.py first.')
    app = LiveVoICEV(load_bge=False)
    print(f'StudyRAG VoI-CEV live server ready at http://127.0.0.1:{port}/ (device=' + app.reader.device + ')', flush=True)
    HTTPServer(('127.0.0.1', port), Handler).serve_forever()
