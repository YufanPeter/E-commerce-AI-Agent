"""Shared evaluation utilities for path setup, datasets, metrics, and result formatting.

Keeping them here avoids duplicating sys.path, dotenv, and metric implementations across scripts.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

# Add the backend root to sys.path so imports such as `from search.xxx import` work,
# matching the bootstrap used by tests under backend.
BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


def load_env() -> None:
    """Load the project-root `.env` used by `llm/client.py`."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # dotenv is optional when the shell already provides environment variables.
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def load_dataset(name: str) -> dict[str, Any]:
    """Read an annotated JSON file from `datasets/`."""
    path = DATASETS_DIR / name
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def install_curl_transport_fallback() -> bool:
    """Send this process's model calls (chat, embedding, rerank) through the system curl.

    Same as setting ``MODEL_HTTP_TRANSPORT=curl`` before start; clients built earlier are
    dropped so the next call picks up the curl transport. Returns whether curl is available.
    """
    import shutil

    from llm import client as llm_client
    from llm import curl_transport
    from rag import reranker

    if shutil.which("curl") is None:
        return False
    os.environ[curl_transport.ENV_VAR] = "curl"
    for factory in (llm_client.get_client, llm_client.get_embedding_client,
                    llm_client._get_ark_embedding_client, llm_client.get_rerank_client,
                    reranker.get_reranker):
        factory.cache_clear()
    return True


# Older name kept for the scripts that still import it.
install_requests_embedding_fallback = install_curl_transport_fallback





# ---------------------------------------------------------------------------
# Retrieval metrics: Recall@K, MRR, and NDCG@K.
# Each metric scores a ranked prediction list against the annotated relevant-ID set.
# ---------------------------------------------------------------------------


def recall_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    """Return relevant products found in the top K divided by all relevant products."""
    if not relevant:
        return 0.0
    topk = predicted[:k]
    hit = sum(1 for pid in topk if pid in relevant)
    return hit / len(relevant)


def reciprocal_rank(predicted: list[str], relevant: set[str]) -> float:
    """Return the reciprocal rank of the first relevant hit, or zero when none is found."""
    for idx, pid in enumerate(predicted, start=1):
        if pid in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    """Return NDCG@K using binary relevance."""
    if not relevant:
        return 0.0
    dcg = 0.0
    for idx, pid in enumerate(predicted[:k], start=1):
        if pid in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def hr(char: str = "=", width: int = 78) -> str:
    return char * width
