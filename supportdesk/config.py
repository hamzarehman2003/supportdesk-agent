"""Central settings, read from environment variables or a local .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM (any LiteLLM model string; swap provider by changing this one line) ---
    llm_model: str = "gemini/gemini-3.5-flash-lite"
    judge_model: str | None = None  # defaults to llm_model
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 4
    llm_min_interval_s: float = 0.0  # set e.g. 4.5 to stay under a 15 requests/min free tier
    # Context window for local Ollama models (ignored for hosted models). Ollama's default
    # of 4096 tokens is too small for five retrieved passages plus the conversation.
    llm_num_ctx: int = 8192

    # --- Retrieval ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    # Chosen by measurement (see the reranker ablation in the README): bge-reranker-base
    # was about 5x slower on CPU and no more accurate on the test set.
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    qdrant_url: str | None = None  # e.g. http://qdrant:6333; unset = embedded on-disk Qdrant
    qdrant_path: str = str(ROOT / "data" / "qdrant")
    collection: str = "docs"
    retrieval_mode: str = "hybrid_rerank"  # dense | hybrid | hybrid_rerank
    candidate_k: int = 10
    top_k: int = 5
    model_cache_dir: str = str(ROOT / ".cache" / "models")

    # --- Storage ---
    database_url: str = f"sqlite:///{(ROOT / 'data' / 'supportdesk.db').as_posix()}"
    checkpoint_sqlite_path: str = str(ROOT / "data" / "checkpoints.db")

    # --- Services ---
    mcp_url: str = "http://localhost:8001/mcp"
    api_url: str = "http://localhost:8000"

    # --- External tools (each degrades gracefully when its key is missing) ---
    tavily_api_key: str | None = None
    resend_api_key: str | None = None
    email_from: str = "SupportDesk <onboarding@resend.dev>"
    # Shared secret used to sign human approvals. The MCP server refuses to send
    # any email that does not carry a valid signature for its exact contents.
    approval_secret: str = "dev-only-change-me"

    # --- Tracing (optional) ---
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgres")

    @property
    def psycopg_dsn(self) -> str:
        """Plain libpq DSN for the LangGraph Postgres checkpointer."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://")


@lru_cache
def get_settings() -> Settings:
    return Settings()
