"""LLM client for the generative-AI component (ODD §5.8).

- Talks to a local Ollama server over its HTTP API (no data leaves the lab machine).
- Structured output: every request passes a JSON schema in Ollama's `format` field, and the reply is
  validated again in code.
- Reproducibility: temperature 0, fixed seed, thinking off. Every request and reply is cached on disk,
  keyed by a hash of (model, model digest, prompt version, system prompt, user prompt, schema), and the
  cache files are released with the paper. Re-running an experiment reads the cache instead of the model.
"""
import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "llm" / "cache"


def _key(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True).encode())
        h.update(b"\x00")
    return h.hexdigest()


class OllamaClient:
    def __init__(self, model, host="http://127.0.0.1:11434", temperature=0.0, seed=2026, think=False,
                 cache_dir=CACHE_DIR, timeout=600):
        self.model, self.host = model, host.rstrip("/")
        self.temperature, self.seed, self.think, self.timeout = temperature, seed, think, timeout
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / f"{model.replace(':', '_').replace('/', '_')}.jsonl"
        self._cache = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text().splitlines():
                rec = json.loads(line)
                self._cache[rec["key"]] = rec
        self.digest = None

    # ----- model identity (recorded with every reply) -----
    def model_digest(self):
        if self.digest is None:
            tags = requests.get(f"{self.host}/api/tags", timeout=30).json()
            wanted = {self.model, self.model if ":" in self.model else f"{self.model}:latest"}
            for m in tags.get("models", []):
                if m["name"] in wanted or m["model"] in wanted:
                    self.digest = m["digest"]
            if self.digest is None:
                raise RuntimeError(f"model {self.model} is not available on {self.host}")
        return self.digest

    def _post(self, path, body, retries=5, wait=60):
        """POST with retries on server errors (5xx), e.g. a transient GPU out-of-memory on the shared
        server (post-lock robustness fix, 20 Nov 2026). Replies are deterministic (temperature 0, fixed
        seed) and cached, so a retry cannot change a result; a request that keeps failing still raises."""
        for attempt in range(retries + 1):
            r = requests.post(f"{self.host}{path}", json=body, timeout=self.timeout)
            if r.status_code < 500 or attempt == retries:
                r.raise_for_status()
                return r
            time.sleep(wait)

    # ----- structured chat -----
    def chat_json(self, system, user, schema, prompt_version):
        key = _key(self.model, prompt_version, system, user, schema)
        if key in self._cache:
            return self._cache[key]["parsed"], True
        digest = self.model_digest()
        body = {"model": self.model, "stream": False, "format": schema, "think": self.think,
                "options": {"temperature": self.temperature, "seed": self.seed},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        t0 = time.time()
        r = self._post("/api/chat", body)
        out = r.json()
        latency = time.time() - t0
        text = out.get("message", {}).get("content", "")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        rec = {"key": key, "model": self.model, "digest": digest, "prompt_version": prompt_version,
               "system": system, "user": user, "raw": text, "parsed": parsed, "latency_s": round(latency, 3),
               "prompt_tokens": out.get("prompt_eval_count"), "output_tokens": out.get("eval_count")}
        with open(self.cache_file, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self._cache[key] = rec
        return parsed, False

    # ----- embeddings (baseline I1) -----
    def embed(self, texts):
        key = _key(self.model, "embed", texts)
        if key in self._cache:
            return self._cache[key]["parsed"], True
        digest = self.model_digest()
        t0 = time.time()
        r = requests.post(f"{self.host}/api/embed", json={"model": self.model, "input": texts}, timeout=self.timeout)
        r.raise_for_status()
        vecs = r.json()["embeddings"]
        rec = {"key": key, "model": self.model, "digest": digest, "prompt_version": "embed",
               "system": "", "user": f"<{len(texts)} texts>", "raw": "", "parsed": vecs,
               "latency_s": round(time.time() - t0, 3), "prompt_tokens": None, "output_tokens": None}
        with open(self.cache_file, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self._cache[key] = rec
        return vecs, False


class MockClient:
    """Deterministic stand-in for tests (no GPU, no server). `responder(system, user, schema)` -> dict."""

    def __init__(self, responder, model="mock"):
        self.responder, self.model, self.digest = responder, model, "mock"

    def chat_json(self, system, user, schema, prompt_version):
        return self.responder(system, user, schema), False

    def embed(self, texts):
        return [[float(len(t) % 7), float(t.count("e")), 1.0] for t in texts], False
