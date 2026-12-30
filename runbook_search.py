import json
import math
import re
import boto3
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[a-zA-Z0-9_.-]+")

RUNBOOKS = [
    {
        "id": "rb-payments-502",
        "service": "payments-api",
        "topic": "502 errors and high latency after deploy",
        "steps": (
            "1. Confirm error_rate_pct > 2% and recent deploy within 30 minutes. "
            "2. Check DB connection pool saturation in CloudWatch. "
            "3. Shift ALB traffic back to previous Blue target group (v2.4.9). "
            "4. Open a P1 incident ticket referencing deploy version and metrics."
        ),
    },
    {
        "id": "rb-search-cache",
        "service": "search-service",
        "topic": "cache miss increase and elevated latency",
        "steps": (
            "1. Check Redis eviction count and TTL configuration. "
            "2. Monitor for 15 minutes; escalate only if error_rate_pct > 2%."
        ),
    },
    {
        "id": "rb-auth-401",
        "service": "auth-api",
        "topic": "spike in 401 unauthorized token failures",
        "steps": (
            "1. Verify Cognito/JWKS signing key rotation status. "
            "2. Check clock skew on API containers and recent IAM policy changes."
        ),
    },
]


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(y * y for y in b)) or 1e-9
    return dot / (na * nb)


class HybridRunbookSearcher:
    """BM25 + Titan Embed v2 semantic search + RRF fusion + optional LLM rerank."""

    def __init__(
        self,
        region: str = "us-east-1",
        enable_embeddings: bool = True,
        enable_rerank: bool = True,
    ):
        self.region = region
        self.enable_embeddings = enable_embeddings
        self.enable_rerank = enable_rerank
        self._bedrock = None
        self.docs = [
            {**rb, "full_text": f"{rb['service']} | {rb['topic']}\n{rb['steps']}"}
            for rb in RUNBOOKS
        ]
        self.bm25 = BM25Okapi([_tokenize(d["full_text"]) for d in self.docs])
        self._doc_embeddings: list[list[float]] | None = None

    def _client(self):
        if self._bedrock is None:
            self._bedrock = boto3.client("bedrock-runtime", region_name=self.region)
        return self._bedrock

    def _embed(self, text: str) -> list[float]:
        resp = self._client().invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=json.dumps({"inputText": text[:4000], "dimensions": 512, "normalize": True}),
        )
        return json.loads(resp["body"].read())["embedding"]

    def _ensure_doc_embeddings(self) -> bool:
        if not self.enable_embeddings:
            return False
        if self._doc_embeddings is not None:
            return True
        try:
            self._doc_embeddings = [self._embed(d["full_text"]) for d in self.docs]
            return True
        except Exception:
            return False

    def _bm25_hits(self, query: str, top_k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [self.docs[idx] for idx, s in ranked if s > 0]

    def _dense_hits(self, query: str, top_k: int = 5) -> list[dict]:
        if not self._ensure_doc_embeddings() or self._doc_embeddings is None:
            return []
        try:
            q_vec = self._embed(query)
        except Exception:
            return []
        scored = [
            (_cosine(q_vec, emb), doc)
            for emb, doc in zip(self._doc_embeddings, self.docs)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    @staticmethod
    def _rrf_fuse(dense: list[dict], bm25: list[dict], k: int = 60, top_n: int = 4) -> list[dict]:
        merged: dict[str, dict] = {}
        for rank, d in enumerate(dense, start=1):
            e = merged.setdefault(d["id"], {**d, "rrf": 0.0})
            e["rrf"] += 1.0 / (k + rank)
        for rank, d in enumerate(bm25, start=1):
            e = merged.setdefault(d["id"], {**d, "rrf": 0.0})
            e["rrf"] += 1.0 / (k + rank)
        return sorted(merged.values(), key=lambda x: x["rrf"], reverse=True)[:top_n]

    def _rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not self.enable_rerank or len(candidates) <= 1:
            return candidates[:top_k]
        preview = "\n\n".join(f"[{i}] {c['full_text']}" for i, c in enumerate(candidates))
        prompt = (
            f"Query: {query}\n"
            f"Rank the {min(top_k, len(candidates))} most relevant runbooks. "
            f"Return ONLY a JSON list of integer indices, e.g. [0, 1].\n\n{preview}"
        )
        try:
            resp = self._client().converse(
                modelId="amazon.nova-micro-v1:0",
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 60, "temperature": 0.0},
            )
            raw = resp["output"]["message"]["content"][0]["text"]
            match = re.search(r"\[[0-9,\s]+\]", raw)
            idxs = json.loads(match.group(0)) if match else []
            ordered = [candidates[i] for i in idxs if 0 <= i < len(candidates)]
            return ordered[:top_k] if ordered else candidates[:top_k]
        except Exception:
            return candidates[:top_k]

    def search(self, query: str, top_k: int = 2) -> dict:
        bm25 = self._bm25_hits(query)
        dense = self._dense_hits(query)
        if dense:
            fused = self._rrf_fuse(dense, bm25, top_n=4)
            mode = "hybrid_rerank" if self.enable_rerank else "hybrid"
            final = self._rerank(query, fused, top_k=top_k)
        else:
            mode = "bm25_fallback"
            final = bm25[:top_k]
        return {
            "retrieval_mode": mode,
            "matches": [
                {
                    "id": d["id"],
                    "service": d["service"],
                    "topic": d["topic"],
                    "steps": d["steps"],
                }
                for d in final
            ],
        }
