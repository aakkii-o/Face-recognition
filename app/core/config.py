from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://user:password@localhost:5432/facedb"
    arcface_ctx_id: int = -1          # -1 = CPU
    recognition_threshold: float = 0.35
    top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
