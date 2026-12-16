"""Baseline I1: sentence-embedding interpreter (ODD §5.2).

Each field value gets a prototype = the mean embedding of training-period requests with that value.
A request is assigned, per field, the value whose prototype is most similar (cosine).
"""
import numpy as np

from llm.tasks import FIELDS


def _unit(m):
    m = np.asarray(m, dtype=float)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class EmbeddingInterpreter:
    def __init__(self, client, train_texts, train_rows, batch=64):
        self.client = client
        vecs = self._embed(list(train_texts), batch)
        self.proto = {}
        rows = train_rows.reset_index(drop=True)
        for f, opts in FIELDS.items():
            col = rows[f].fillna("None")
            self.proto[f] = {o: _unit(vecs[(col == o).values].mean(axis=0)) for o in opts if (col == o).any()}

    def _embed(self, texts, batch):
        out = []
        for i in range(0, len(texts), batch):
            v, _ = self.client.embed(texts[i:i + batch])
            out.extend(v)
        return _unit(out)

    def interpret_many(self, texts, batch=64):
        vecs = self._embed(list(texts), batch)
        res = []
        for v in vecs:
            res.append({f: max(p, key=lambda o: float(p[o] @ v)) for f, p in self.proto.items()})
        return res
