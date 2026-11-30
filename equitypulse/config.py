"""
FILE: equitypulse/config.py
WHAT IT DOES: Reads the .env file into one Settings object and enforces the Track B rules
  (model must be 8B parameters or smaller, TLS certificate must exist, secrets never printed).
FLOW POSITION: Step 0 - every command loads settings from here first.
READS: .env (and process environment variables)      WRITES: nothing
"""
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
MAX_MODEL_BILLIONS = 8.0


def model_size_billions(name: str):
    """Parse the parameter count out of a model id ('llama3.1:8b' -> 8.0). None if unknown."""
    moe = re.search(r"(\d+)x(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", name.lower())  # mixture of experts: 8x7b = 56B
    if moe:
        return int(moe.group(1)) * float(moe.group(2))
    sizes = re.findall(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", name.lower())
    return float(sizes[-1]) if sizes else None


@dataclass
class Settings:
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_ca_cert: str = ""
    emb_base_url: str = ""
    emb_api_key: str = ""
    emb_model: str = "bge-small-en-v1.5"
    emb_ca_cert: str = ""
    data_dir: Path = ROOT / "data" / "annual"
    index_dir: Path = ROOT / "data" / "index"
    results_dir: Path = ROOT / "results"
    token_budget: int = 15000
    rate_limit: int = 30          # requests per minute
    tpm_limit: int = 7500         # tokens per minute (Groq free tier is about 8000)
    emb_rate_limit: int = 0       # embedding requests per minute; 0 = same as rate_limit
    allow_oversize: bool = False  # dry runs only; traces are then marked NON-COMPLIANT
    test_mode: bool = False       # set by the test suite; traces are marked TEST DATA
    max_steps: int = 10
    agent_mode: str = "multi"      # "multi" (supervisor + specialists) or "single" (one planner)
    declared_size_b: float = 0.0   # EP_LLM_MODEL_SIZE_B, only for model names that do not state a size
    orchestrator: str = "auto"     # auto | langgraph | builtin
    vector_store: str = "auto"     # auto | chroma | numpy
    reranker: str = "auto"         # auto | flashrank | builtin
    rerank_model: str = "ms-marco-TinyBERT-L-2-v2"
    tracing_backend: str = "auto"  # auto | otel | builtin
    otel_endpoint: str = ""
    report_token_budget: int = 20000
    max_pages: int = 6000          # pages kept in the corpus; 0 = no limit

    @property
    def model_size(self):
        """Size stated in the model name; otherwise the size you declared. The name always wins."""
        size = model_size_billions(self.llm_model)
        return size if size is not None else (self.declared_size_b or None)

    @property
    def model_compliant(self) -> bool:
        return self.model_size is not None and self.model_size <= MAX_MODEL_BILLIONS

    def check_model(self):
        """Raise a readable error unless the model is known to be 8B or smaller."""
        if self.model_compliant or self.allow_oversize:
            return
        problem = (f"its size is unknown. If you are sure it is 8B or smaller, set EP_LLM_MODEL_SIZE_B"
                   if self.model_size is None else f"it is a {self.model_size:g}B model")
        raise SystemExit(
            f"\nEP_LLM_MODEL={self.llm_model or '(empty)'} is not allowed: {problem}. Track B allows at most 8B.\n"
            "Choose one (see docs/MODEL_CHOICE.md):\n"
            "  1. Ask your mentor for the course-provided <=8B endpoint.\n"
            "  2. Local Ollama:  EP_LLM_BASE_URL=http://localhost:11434/v1  EP_LLM_MODEL=llama3.1:8b  EP_LLM_API_KEY=ollama\n"
            "  3. Dry run only:  add EP_ALLOW_OVERSIZE=true (all traces get marked NON-COMPLIANT).\n")


def _path(value: str) -> str:
    """Resolve a relative path from .env against the project root."""
    if not value:
        return ""
    p = Path(value)
    return str(p if p.is_absolute() else ROOT / p)


def load_settings(env_file=None) -> Settings:
    env = dict(dotenv_values(env_file or ROOT / ".env"))
    env.update({k: v for k, v in os.environ.items() if k.startswith("EP_")})
    g = lambda k, d="": (env.get(k) or d).strip()
    truthy = lambda k: g(k).lower() in ("1", "true", "yes")
    data = Path(_path(g("EP_DATA_DIR", "data/annual")))
    return Settings(
        llm_base_url=g("EP_LLM_BASE_URL").rstrip("/"), llm_api_key=g("EP_LLM_API_KEY"),
        llm_model=g("EP_LLM_MODEL"), llm_ca_cert=_path(g("EP_LLM_CA_CERT")),
        emb_base_url=g("EP_EMB_BASE_URL").rstrip("/"), emb_api_key=g("EP_EMB_API_KEY"),
        emb_model=g("EP_EMB_MODEL", "bge-small-en-v1.5"), emb_ca_cert=_path(g("EP_EMB_CA_CERT")),
        data_dir=data, index_dir=Path(_path(g("EP_INDEX_DIR", "data/index"))),
        results_dir=Path(_path(g("EP_RESULTS_DIR", "results"))),
        token_budget=int(g("EP_TOKEN_BUDGET", "15000")), rate_limit=int(g("EP_RATE_LIMIT", "30")),
        tpm_limit=int(g("EP_TPM_LIMIT", "7500")), emb_rate_limit=int(g("EP_EMB_RATE_LIMIT", "0")), allow_oversize=truthy("EP_ALLOW_OVERSIZE"),
        test_mode=truthy("EP_TEST_MODE"),
        agent_mode="single" if g("EP_AGENT_MODE").lower() == "single" else "multi",
        declared_size_b=float(g("EP_LLM_MODEL_SIZE_B", "0")),
        orchestrator=g("EP_ORCHESTRATOR", "auto").lower(), vector_store=g("EP_VECTOR_STORE", "auto").lower(),
        reranker=g("EP_RERANKER", "auto").lower(), rerank_model=g("EP_RERANK_MODEL", "ms-marco-TinyBERT-L-2-v2"),
        tracing_backend=g("EP_TRACING", "auto").lower(), otel_endpoint=g("EP_OTEL_ENDPOINT"),
        report_token_budget=int(g("EP_REPORT_TOKEN_BUDGET", "20000")),
        max_pages=int(g("EP_MAX_PAGES", "6000")))
