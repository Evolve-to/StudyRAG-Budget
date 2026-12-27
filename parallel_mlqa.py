"""Regenerate four aligned query languages against one English index."""
import json
import zipfile
import numpy as np
from common import W, E
from prepare_v3 import corpus
from rebuild_features import extract, Encoder, SQuAD2Reader, CrossEncoderVerifier


def aligned():
    pool, docs = corpus("test_v3")
    lookup = {}
    with zipfile.ZipFile(W / "MLQA.zip") as z:
        for lang in ("hi", "de", "es", "en"):
            data = json.loads(
                z.read(f"MLQA_V1/test/test-context-en-question-{lang}.json")
            )["data"]
            lookup[lang] = {
                q["id"]: (
                    q["question"],
                    p["context"],
                    [a["text"] for a in q["answers"]],
                )
                for a in data
                for p in a["paragraphs"]
                for q in p["qas"]
            }
    common = [x for x in pool if all(x["uid"] in l for l in lookup.values())]
    for x in common:
        for l in lookup.values():
            _, doc, refs = l[x["uid"]]
            assert doc == x["gold_doc"] and refs == x["refs"]
    print(len(common), flush=True)
    return docs, common, lookup


if __name__ == "__main__":
    out = E / "rebuilt"
    out.mkdir(exist_ok=True)
    docs, items, lk = aligned()
    vectors = np.load(W / "docs.npy")
    enc, reader, mini = Encoder(), SQuAD2Reader(), CrossEncoderVerifier()
    for lang, lex in lk.items():
        batch = [dict(x, q=lex[x["uid"]][0]) for x in items]
        scores = enc.encode(["query: " + x["q"] for x in batch]) @ vectors.T
        rows = []
        for i, x in enumerate(batch):
            r = extract(
                x, docs, scores[i], docs.index(x["gold_doc"]), reader, mini, None
            )
            r["title_id"] = i
            rows.append(r)
        (out / f"aligned_{lang}.json").write_text(
            json.dumps(rows, separators=(",", ":"))
        )
        print(lang, len(rows), flush=True)
