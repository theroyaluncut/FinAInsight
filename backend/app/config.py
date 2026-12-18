from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(ROOT / ".env"), ".env"), extra="ignore", case_sensitive=False
    )

    environment: str = "development"  # set to "production" to enable startup safety checks
    secret_key: str = "dev-only-insecure-secret-change-me-please-0123456789"
    database_url: str = f"sqlite:///{(ROOT / 'backend' / 'finainsight.db').as_posix()}"
    access_token_minutes: int = 30
    refresh_token_days: int = 7
    login_max_failures: int = 5
    login_window_seconds: int = 60

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    llm_provider: str = "auto"  # auto | openai | extractive
    openai_chat_base_url: str = ""  # override the OpenAI Chat Completions endpoint, e.g. an internal gateway; empty = api.openai.com/v1
    summary_model: str = "gpt-4o"
    chat_model: str = "gpt-4o"
    sentiment_model: str = "gpt-4o-mini"
    allow_external_confidential: bool = False

    market_provider: str = "auto"  # auto | finnhub | yahoo | simulated
    finnhub_api_key: str = ""
    quote_ttl_seconds: int = 15
    history_ttl_seconds: int = 900

    # Hybrid search: BM25 (SQLite chunks) + dense vectors (ChromaDB), fused with reciprocal-rank fusion.
    # "auto" = OpenAI-compatible embeddings when LLM_API_KEY is set (for non-confidential documents), else a local ONNX model.
    embedding_provider: str = "auto"  # auto | openai | local | hash
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 0  # 0 = model default (1536 for text-embedding-3-small); smaller values need a text-embedding-3 model
    embedding_base_url: str = "https://api.openai.com/v1"  # any OpenAI-compatible endpoint (e.g. Azure OpenAI, a gateway)
    # Deliberately not named OPENAI_API_KEY: that name is commonly set as a system/user environment variable for
    # unrelated tools, and (being an OS env var) it would silently outrank this value. Shared by the chat/summary/
    # sentiment LLM provider above (OPENAI_CHAT_BASE_URL overrides its endpoint) and the embeddings provider below.
    llm_api_key: str = ""
    embedding_timeout_seconds: float = 20.0
    local_embedding_dir: str = ""  # folder with model.onnx + tokenizer.json (default: Chroma's cache)
    chroma_path: str = str(ROOT / "backend" / "data" / "chroma")
    hybrid_enabled: bool = True
    hybrid_candidates: int = 40
    hybrid_fusion: str = "weighted"  # rrf (rank-based) | weighted (score-based: normalised BM25 and cosine similarity)
    hybrid_rrf_k: int = 60
    hybrid_keyword_share: float = 0.5  # weighted fusion: weight of the keyword score (semantic gets 1 - this)
    hybrid_keyword_weight: float = 1.0
    hybrid_semantic_weight: float = 1.0

    max_upload_mb: int = 15
    summary_segment_chars: int = 14000
    chat_top_k: int = 6
    chat_min_score: float = 0.6

    seed_admin_password: str = "Admin!2026demo"
    seed_analyst_password: str = "Analyst!2026demo"
    seed_pm_password: str = "Pm!2026demo"

    def production_problems(self) -> list[str]:
        """Settings that must not reach production. Empty list means safe."""
        problems = []
        if self.secret_key.startswith("dev-only") or len(self.secret_key) < 32:
            problems.append("SECRET_KEY is the insecure default or shorter than 32 characters")
        defaults = (Settings.model_fields["seed_admin_password"].default, Settings.model_fields["seed_analyst_password"].default,
                    Settings.model_fields["seed_pm_password"].default)
        if self.seed_admin_password in defaults or self.seed_analyst_password in defaults or self.seed_pm_password in defaults:
            problems.append("SEED_*_PASSWORD still has a published default; set your own (or do not seed demo users)")
        if "*" in self.cors_list:
            problems.append("CORS_ORIGINS must not contain '*'")
        return problems

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
