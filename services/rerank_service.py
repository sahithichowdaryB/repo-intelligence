from typing import Any, Protocol

from backend.core.config import Settings, load_settings, settings
from services.search_text import build_rerank_passage


def normalize_rerank_scores(raw_scores: list[float]) -> list[float]:
    """Map cross-encoder logits to [0, 1] for display (higher = more relevant)."""
    if not raw_scores:
        return []
    lo = min(raw_scores)
    hi = max(raw_scores)
    span = hi - lo
    if span == 0:
        return [1.0] * len(raw_scores)
    return [(score - lo) / span for score in raw_scores]


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]: ...


class CrossEncoderRerankService:
    """Re-score retrieval hits with a cross-encoder for sharper relevance ordering."""

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.rerank_model
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        pairs = [(query, build_rerank_passage(candidate)) for candidate in candidates]
        scores = self.model.predict(pairs)
        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        raw_scores = [float(s) for s in scores]
        normalized_scores = normalize_rerank_scores(raw_scores)
        cfg = load_settings()
        raw_span = max(raw_scores) - min(raw_scores)
        blend_retrieval = raw_span < cfg.rerank_flat_span_threshold

        scored = []
        for candidate, raw_score, rerank_norm in zip(
            candidates, raw_scores, normalized_scores, strict=True
        ):
            retrieval = float(candidate.get("score") or 0.0)
            if blend_retrieval:
                final_score = (
                    cfg.rerank_retrieval_blend * retrieval
                    + (1.0 - cfg.rerank_retrieval_blend) * rerank_norm
                )
            else:
                final_score = rerank_norm
            scored.append(
                {
                    **candidate,
                    "retrieval_score": retrieval,
                    "rerank_score": raw_score,
                    "score": final_score,
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


class NoOpRerankService:
    """Passthrough when reranking is disabled."""

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        trimmed = candidates[:top_k]
        return [
            {key: value for key, value in item.items() if key != "retrieval_score"}
            for item in trimmed
        ]


def create_rerank_service(cfg: Settings | None = None) -> Reranker:
    cfg = cfg or load_settings()
    if cfg.rerank_enabled:
        return CrossEncoderRerankService(model_name=cfg.rerank_model)
    return NoOpRerankService()
