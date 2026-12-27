"""Frozen multilingual retrieval, SQuAD-2.0 reader, and Cross-Encoder verification wrappers.

Supports CUDA BF16 (e.g., RTX 5060 8 GB) with 32-window micro-batching to avoid VRAM spill,
and automatic CPU fallback when CUDA is unavailable.
"""
from pathlib import Path
import numpy as np
import torch
from transformers import (
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from common import W
from evidence_graph import aggregate_passage_spans, extract_span_sentence


def _resolve_model(local_subdir: str, hf_id: str) -> str:
    local_dir = W / 'models_v3' / local_subdir
    if (local_dir / 'config.json').exists() and (
        (local_dir / 'model.safetensors').exists() or (local_dir / 'pytorch_model.bin').exists()
    ):
        return str(local_dir)
    return hf_id


class SQuAD2Reader:
    """mDeBERTa-v3-base fine-tuned on SQuAD 2.0 with official min_null_score & distinct-span graph."""

    def __init__(self, model_path: str = None, device: str = None, max_win_batch: int = 32):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        self.max_win_batch = max_win_batch
        src = model_path or _resolve_model('mdeberta-squad2', 'timpal0l/mdeberta-v3-base-squad2')
        self.tok = AutoTokenizer.from_pretrained(src)
        self.net = AutoModelForQuestionAnswering.from_pretrained(src, dtype=self.dtype).to(self.device).eval()

    @torch.inference_mode()
    def read(self, pairs: list) -> list:
        """Extract answer spans + SQuAD-2.0 null-calibrated confidence + distinct-span margin."""
        qs = [q for q, _ in pairs]
        ds = [d for _, d in pairs]
        enc = self.tok(
            qs, ds, padding=True, truncation='only_second', max_length=384,
            stride=128, return_overflowing_tokens=True, return_offsets_mapping=True, return_tensors='pt'
        )
        offsets = enc.pop('offset_mapping').numpy()
        which = enc.pop('overflow_to_sample_mapping').numpy()
        seq_ids_list = [enc.sequence_ids(w) for w in range(len(which))]
        attn_lens = enc['attention_mask'].sum(dim=1).numpy()

        st_parts, en_parts = [], []
        for w0 in range(0, len(which), self.max_win_batch):
            batch_in = {k: v[w0:w0 + self.max_win_batch].to(self.device, non_blocking=True) for k, v in enc.items()}
            out = self.net(**batch_in)
            st_parts.append(out.start_logits.float().cpu().numpy())
            en_parts.append(out.end_logits.float().cpu().numpy())
        st_all = np.concatenate(st_parts, axis=0)
        en_all = np.concatenate(en_parts, axis=0)

        per_sample = {j: [] for j in range(len(pairs))}
        for w_i, s_j in enumerate(which):
            per_sample[int(s_j)].append(w_i)

        results = []
        for s_j in range(len(pairs)):
            doc = ds[s_j]
            w_list = per_sample[s_j]
            token_cost = int(sum(attn_lens[w_i] for w_i in w_list))
            min_null = float('inf')
            raw_spans = {}

            for w_i in w_list:
                a, b = st_all[w_i], en_all[w_i]
                cls_sc = float(a[0] + b[0])
                if cls_sc < min_null:
                    min_null = cls_sc
                valid = np.array([v == 1 for v in seq_ids_list[w_i]])
                if not valid.any():
                    continue
                span = a[:, None] + b[None, :]
                idx = np.arange(len(a))
                ok = valid[:, None] & valid[None, :] & (idx[:, None] <= idx[None, :]) & (idx[:, None] + 30 > idx[None, :])
                span[~ok] = -np.inf
                flat = span.ravel()
                k_top = min(20, int(ok.sum()))
                if k_top <= 0:
                    continue
                for fi in np.argpartition(flat, -k_top)[-k_top:]:
                    sc = float(flat[fi])
                    if not np.isfinite(sc):
                        continue
                    u, v = np.unravel_index(fi, span.shape)
                    lo, hi = int(offsets[w_i, u, 0]), int(offsets[w_i, v, 1])
                    if hi <= lo:
                        continue
                    if (lo, hi) not in raw_spans or sc > raw_spans[(lo, hi)]:
                        raw_spans[(lo, hi)] = sc

            agg = aggregate_passage_spans(doc, raw_spans)
            agg['null_min'] = round(0.0 if not np.isfinite(min_null) else min_null, 4)
            agg['ans_score'] = round(agg['logit'] - agg['null_min'], 4)
            agg['token_cost'] = token_cost
            results.append(agg)
        return results


class CrossEncoderVerifier:
    """Multilingual Cross-Encoder for Top-K passage reranking and RECONSIDER marked-sentence check."""

    PRESETS = {
        'mminilm': ('mmarco-ce', 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'),
        'bgem3': ('bge-reranker-v2-m3', 'BAAI/bge-reranker-v2-m3'),
    }

    def __init__(self, preset: str = 'mminilm', model_path: str = None, device: str = None):
        self.preset = preset
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        local_sub, hf_id = self.PRESETS[preset]
        src = model_path or _resolve_model(local_sub, hf_id)
        self.tok = AutoTokenizer.from_pretrained(src)
        self.net = AutoModelForSequenceClassification.from_pretrained(src, dtype=self.dtype).to(self.device).eval()

    @torch.inference_mode()
    def score_pairs(self, qs: list, docs: list, max_length: int = 512, batch_size: int = 32) -> tuple:
        """Return (logits list, total non-padded CE input tokens)."""
        scores = []
        total_toks = 0
        for i in range(0, len(qs), batch_size):
            enc = self.tok(
                qs[i:i + batch_size], docs[i:i + batch_size],
                padding=True, truncation=True, max_length=max_length, return_tensors='pt'
            )
            total_toks += int(enc['attention_mask'].sum().item())
            logits = self.net(**{k: v.to(self.device, non_blocking=True) for k, v in enc.items()}).logits
            scores.extend(logits.squeeze(-1).float().cpu().tolist())
        return [round(float(x), 4) for x in scores], total_toks

    def score_local_sentences(self, q: str, docs: list, spans: list) -> tuple:
        """RECONSIDER-style verification on marked local sentences surrounding extracted spans."""
        sents = [extract_span_sentence(d, c['lo'], c['hi']) for d, c in zip(docs, spans)]
        return self.score_pairs([q] * len(sents), sents, max_length=256)
