from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_project_root = Path(__file__).resolve().parent.parent.parent
_env_file = _project_root / ".env"


class BotSettings(BaseSettings):

    TELEGRAM_BOT_TOKEN: str = ""
    WEBHOOK_BASE_URL: str = ""
    WEBHOOK_PATH: str = "/tg/webhook"
    WEBHOOK_SECRET_TOKEN: str = ""
    WEBAPP_HOST: str = "0.0.0.0"
    WEBAPP_PORT: int = 8000

    model_config = SettingsConfigDict(
        env_file=_env_file,
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @property
    def webhook_url(self) -> str:
        return f"{self.WEBHOOK_BASE_URL.rstrip('/')}{self.WEBHOOK_PATH}"

    @property
    def webhook_secret(self) -> str | None:
        return self.WEBHOOK_SECRET_TOKEN or None

    def validate(self) -> None:
        errors = []
        if not self.TELEGRAM_BOT_TOKEN:
            errors.append("TELEGRAM_BOT_TOKEN не задан (получите токен у @BotFather)")
        if not self.WEBHOOK_BASE_URL:
            errors.append(
                "WEBHOOK_BASE_URL не задан (публичный HTTPS-адрес, например https://example.com)"
            )
        if errors:
            raise RuntimeError(
                "Заполните поля в .env: " + "; ".join(errors)
            )


@lru_cache
def get_settings() -> BotSettings:
    return BotSettings()
