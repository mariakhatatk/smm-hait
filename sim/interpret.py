"""Use Case 2: task interpretation and case retrieval (ODD §5.2; paper Eq. 27-28).

I0 is the paper's keyword method: keyword counts form a feature vector, normalised to unit length
(Eq. 27), and compared with stored cases by cosine similarity (Eq. 28). Field values are read by
majority keyword class; a field with no keyword gets the most frequent value in the training period.
The keyword lists were written from the request vocabulary, so I0 is a *strong* keyword baseline.
The retrieval step itself is case-based reasoning (Aamodt & Plaza, 1994).
"""
import numpy as np

FIELDS = {
    "TaskType": {
        "Physical": ["assembl", "mount", "fit ", "bracket", "housing", "gearbox", "sub-module"],
        "Cognitive": ["inspect", "defect", "tolerance", "cnc", "quality", "classification", "review"],
        "Mixed": ["setup", "changeover", "retool", "fixture"],
    },
    "TaskComplexity": {
        "Easy": ["simple", "routine", "quick", "easy"],
        "Medium": ["standard", "moderate", "normal"],
        "Hard": ["complex", "difficult", "tricky", "non-standard"],
    },
    "KnowledgeType": {
        "Explicit": ["sop", "manual", "documented", "spec sheet"],
        "Implicit": ["usual", "normally", "experience", "last time"],
        "Tacit": ["feel", "touch", "judgement", "hard to explain", "just know"],
    },
    "ToolsUsed": {
        "Software": ["mes ", "software"],
        "Tools": ["hand tools", "torque", "wrench"],
    },
}
VOCAB = [kw for field in FIELDS.values() for kws in field.values() for kw in kws]


def keyword_counts(text):
    t = f" {text.lower()} "
    return np.array([t.count(kw) for kw in VOCAB], dtype=float)


def feature_vector(text):
    """Paper Eq. 27: keyword-count vector normalised to unit length (zero vector if no keyword)."""
    v = keyword_counts(text)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class KeywordInterpreter:
    """I0: reads TaskType, TaskComplexity, KnowledgeType, ToolsUsed from a request by keyword majority."""

    name = "keyword"

    def __init__(self, history_rows):
        self.default = {f: history_rows[f].fillna("None").mode().iloc[0] for f in FIELDS}
        self.default["ToolsUsed"] = "None"

    def interpret(self, text):
        t = f" {text.lower()} "
        out = {}
        for field, classes in FIELDS.items():
            scores = {c: sum(t.count(kw) for kw in kws) for c, kws in classes.items()}
            best = max(scores.values())
            out[field] = max(scores, key=scores.get) if best > 0 else self.default[field]
        return out


class CaseBase:
    """Stored cases (paper Eq. 29) with unit feature vectors, for cosine retrieval (Eq. 28)."""

    def __init__(self):
        self.vecs, self.success = [], []

    def add(self, vec, success):
        self.vecs.append(vec)
        self.success.append(float(success))

    def retrieve(self, vec, k):
        """Return (max cosine similarity, success rate of the k most similar cases)."""
        if not self.vecs or not vec.any():
            return 0.0, np.nan
        sims = np.vstack(self.vecs) @ vec                    # unit vectors: dot product = cosine
        top = np.argsort(-sims, kind="stable")[:k]
        return float(sims[top[0]]), float(np.mean(np.asarray(self.success)[top]))
