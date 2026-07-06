from pathlib import Path
from typing import Optional

# pydantic v2 moved `BaseSettings` to the `pydantic-settings` package.
# Try to import from there first for compatibility, falling back to pydantic v1 style.
try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    _USE_PYDANTIC_SETTINGS = True
except Exception:
    try:
        from pydantic import BaseSettings
        _USE_PYDANTIC_SETTINGS = False
    except Exception:
        # Minimal fallback when pydantic is not available (allows running in constrained envs).
        class BaseSettings:  # type: ignore
            pass

        _USE_PYDANTIC_SETTINGS = False


class Settings(BaseSettings):
    # make credentials optional so Settings() can be instantiated in CI or
    # environments that don't have all secrets set; code using them should
    # handle missing values gracefully.
    notion_api_key: Optional[str] = None
    notion_page_id: Optional[str] = None

    openrouter_api_key: Optional[str] = None
    openrouter_embeddings_url: str = "https://openrouter.ai/v1/embeddings"
    openrouter_chat_url: str = "https://openrouter.ai/v1/chat/completions"
    openrouter_embedding_model: str = "text-embedding-3-small"
    openrouter_chat_model: str = "gpt-4o-mini"

    embedding_provider: str = "auto"  # auto, openrouter, sentence_transformers, dummy
    local_embedding_model: str = "all-MiniLM-L6-v2"
    # Allow forcing the use of the DummyEmbeddingProvider for offline testing
    use_dummy_embeddings: bool = False

    chroma_directory: str = "storage/chroma"
    chroma_collection_name: str = "mentor_ia"
    chroma_db_impl: str = "duckdb+parquet"
    vector_store: str = "chroma"

    storage_manifest_path: str = "storage/manifest.json"
    evaluation_report_path: str = "storage/evaluation_report.json"
    chunk_max_tokens: int = 600
    chunk_overlap: int = 80

    if _USE_PYDANTIC_SETTINGS:
        # allow extra keys in .env (some providers/tools add unexpected vars)
        model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")
    else:
        class Config:
            env_file = ".env"
            case_sensitive = False
            extra = "ignore"

        # If pydantic isn't installed, provide a simple __init__ that reads from environment
        # and a .env file via python-dotenv (if available). This keeps the app runnable
        # in environments where installing packages isn't possible.
        def __init__(self, **kwargs):
            import os
            try:
                from dotenv import load_dotenv
                load_dotenv(self.Config.env_file)
            except Exception:
                pass

            for name, typ in getattr(self.__class__, '__annotations__', {}).items():
                # prefer explicit kwargs, then env var (UPPERCASE), then class default
                if name in kwargs:
                    value = kwargs[name]
                else:
                    env_name = name.upper()
                    value = os.environ.get(env_name)
                    if value is None:
                        value = getattr(self.__class__, name)

                # type conversions for common types
                if isinstance(value, str) and typ == bool:
                    value = value.lower() in ("1", "true", "yes", "on")
                if isinstance(value, str) and typ == int:
                    try:
                        value = int(value)
                    except Exception:
                        pass

                setattr(self, name, value)
