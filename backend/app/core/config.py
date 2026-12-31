"""Configuration and SLO thresholds for RiskShield Fraud Scoring Engine."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RISKSHIELD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RiskShield Fraud & Feature Store API"
    app_version: str = "1.0.0"
    environment: str = "production"

    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    artifacts_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "artifacts")
    data_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "data")
    database_url: str = "sqlite:///./riskshield_audit.db"
    redis_url: str = "memory://"

    # Decision & Drift thresholds
    psi_warn_threshold: float = 0.10
    psi_alert_threshold: float = 0.25

    # Security
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5174",
            "http://localhost:3000",
            "http://127.0.0.1:5174",
        ]
    )
    api_key_enabled: bool = False
    api_key: str = ""
    rate_limit_score: str = "600/minute"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
