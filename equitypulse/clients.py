"""
FILE: equitypulse/clients.py
WHAT IT DOES: The only code that talks to the network.
  - LLMClient: OpenAI-compatible /chat/completions with disk cache, rate limiting (requests and
    tokens per minute), retry with backoff, and a per-query token budget.
  - EmbeddingClient: OpenAI-compatible /embeddings with batching, cache and custom CA certificate.
FLOW POSITION: Used by index.py (embeddings), agents.py / baseline.py (LLM).
READS: results/cache        WRITES: results/cache  (API keys are never cached or logged)
"""
import hashlib
import json
import re
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import requests

from .config import MAX_MODEL_BILLIONS, model_size_billions


class APIError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class RateLimiter:
    """Sliding one-minute window over request count and token count."""

    def __init__(self, rpm, tpm=0):
        self.rpm, self.tpm, self.events, self.lock = rpm, tpm, deque(), threading.Lock()

    def wait(self, tokens=0):
        with self.lock:
            while True:
                now = time.time()
                while self.events and now - self.events[0][0] > 60:
                    self.events.popleft()
                used = sum(t for _, t in self.events)
                full = (self.rpm and len(self.events) >= self.rpm) or (self.tpm and self.events and used + tokens > self.tpm)
                if not full:
                    self.events.append((now, tokens))
                    return
                time.sleep(max(0.5, 60 - (now - self.events[0][0])))


class DiskCache:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def key(self, payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def get(self, key):
        path = self.folder / f"{key}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):  # missing, empty or cut off: ask the API again
            return None

    def put(self, key, value):
        path = self.folder / f"{key}.json"
        partial = path.with_suffix(".tmp")  # an interrupted write must not leave a broken cache entry
        partial.write_text(json.dumps(value), encoding="utf-8")
        partial.replace(path)


def _post(url, key, payload, ca_cert, timeout=90, retries=5):
    verify = ca_cert or True  # TLS verification is never switched off
    if ca_cert and not Path(ca_cert).exists():
        raise APIError(f"CA certificate not found: {ca_cert} (copy it into the certs/ folder)")
    delay = 2.0
    for attempt in range(retries):
        try:
            r = requests.post(url, json=payload, headers={"Authorization": f"Bearer {key}"}, timeout=timeout, verify=verify)
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise APIError(f"Network error calling {url}: {type(e).__name__}: {str(e)[:200]}")
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (408, 429, 500, 502, 503, 504) or attempt == retries - 1:
                raise APIError(f"HTTP {r.status_code} from {url}: {r.text[:300]}")
            retry_after = r.headers.get("retry-after", "")
            if retry_after.replace(".", "").isdigit():
                if float(retry_after) > 120:
                    raise APIError(f"Rate limit: server asks to wait {retry_after}s (daily quota reached?). Resume later.")
                delay = max(delay, float(retry_after))
        time.sleep(delay)
        delay *= 2


def estimate_tokens(text: str):
    return max(1, len(text) // 4)


class LLMClient:
    def __init__(self, settings, use_cache=True):
        self.s = settings
        self.cache = DiskCache(settings.results_dir / "cache" / "llm")
        self.use_cache = use_cache
        self.limiter = RateLimiter(settings.rate_limit, settings.tpm_limit)

    def chat(self, messages, tracer=None, name="llm", json_mode=False, max_tokens=600, temperature=0.0, budget=None):
        """Return the reply text. `budget` is a dict {'used': int, 'limit': int} shared by one query."""
        prompt = "\n\n".join(f"[{m['role']}] {m['content']}" for m in messages)
        estimate = estimate_tokens(prompt) + max_tokens
        if budget is not None and budget["used"] + estimate_tokens(prompt) > budget["limit"]:
            raise BudgetExceeded(f"token budget {budget['limit']} would be exceeded")
        payload = {"model": self.s.llm_model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if "gpt-oss" in self.s.llm_model:  # reasoning model (dry runs only): keep hidden reasoning short
            payload.update(reasoning_effort="low", max_tokens=max_tokens + 800)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        span = tracer.start(name, "llm", model=self.s.llm_model, prompt=prompt) if tracer else None
        key = self.cache.key([self.s.llm_base_url, payload])
        data = self.cache.get(key) if self.use_cache else None
        cached = data is not None
        try:
            if data is None:
                self.limiter.wait(estimate)
                url = f"{self.s.llm_base_url}/chat/completions"
                try:
                    data = _post(url, self.s.llm_api_key, payload, self.s.llm_ca_cert)
                except APIError as e:
                    if json_mode and "HTTP 400" in str(e):  # server rejects/fails JSON mode: retry as plain text
                        payload.pop("response_format")
                        data = _post(url, self.s.llm_api_key, payload, self.s.llm_ca_cert)
                    else:
                        raise
                self.cache.put(key, data)
            served = model_size_billions(str(data.get("model", "")))
            if served is not None and served > MAX_MODEL_BILLIONS and not self.s.allow_oversize:
                raise APIError(f"the endpoint answered with {data['model']} ({served:g}B), above the 8B limit")
            text = data["choices"][0]["message"].get("content") or ""
        except Exception as e:
            if span:
                tracer.end(span, status="error", error=str(e)[:300])
            raise
        usage = data.get("usage") or {}
        tin = usage.get("prompt_tokens", estimate_tokens(prompt))
        tout = usage.get("completion_tokens", estimate_tokens(text))
        if budget is not None:
            budget["used"] += tin + tout
        if span:
            tracer.end(span, output=text, tokens_in=tin, tokens_out=tout, cached=cached,
                       served_model=data.get("model", ""))
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class EmbeddingClient:
    BATCH = 16  # the course embedding server rejects larger batches (HTTP 422)

    def __init__(self, settings):
        self.s = settings
        self.cache = DiskCache(settings.results_dir / "cache" / "emb")
        self.limiter = RateLimiter(settings.emb_rate_limit or settings.rate_limit)

    def embed(self, texts, is_query=False, progress=False):
        """Return an L2-normalised matrix. bge models want an instruction prefix on queries only."""
        prefix = "Represent this sentence for searching relevant passages: " if is_query and "bge" in self.s.emb_model else ""
        texts = [(prefix + t)[:1600] for t in texts]  # stay under the 512-token limit
        keys = [self.cache.key([self.s.emb_model, self.s.emb_base_url, t]) for t in texts]
        vectors = [self.cache.get(k) for k in keys]
        missing = [i for i, v in enumerate(vectors) if v is None]
        for start in range(0, len(missing), self.BATCH):
            batch = missing[start:start + self.BATCH]
            self.limiter.wait()
            vecs = self._embed_batch([texts[i] for i in batch])
            for i, v in zip(batch, vecs):
                vectors[i] = v
                self.cache.put(keys[i], v)
            if progress and (start // self.BATCH) % 10 == 0:
                print(f"    embedded {start + len(batch)}/{len(missing)}")
        m = np.array(vectors, dtype=np.float32)
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)

    def _embed_batch(self, batch):
        payload = {"model": self.s.emb_model, "input": batch}
        try:
            data = _post(f"{self.s.emb_base_url}/embeddings", self.s.emb_api_key, payload, self.s.emb_ca_cert)
        except APIError as e:
            # number-heavy text can exceed 512 tokens even under 1600 characters: shorten and retry
            msg = str(e)
            too_long = "HTTP 400" in msg or "HTTP 413" in msg or ("HTTP 422" in msg and "tokens" in msg)
            if not too_long or (len(batch) == 1 and len(batch[0]) <= 200):
                raise
            self.limiter.wait()
            if len(batch) > 1:  # split the batch so that only the oversized text gets shortened
                half = len(batch) // 2
                first = self._embed_batch(batch[:half])
                self.limiter.wait()
                return first + self._embed_batch(batch[half:])
            return self._embed_batch([batch[0][:len(batch[0]) * 2 // 3]])
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0))]
