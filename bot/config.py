from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class ProviderDefaults:
    key_env: str
    base_url_env: str
    model_env: str
    default_base_url: str | None
    default_model: str


PROVIDER_DEFAULTS: dict[str, ProviderDefaults] = {
    "openai": ProviderDefaults(
        key_env="OPENAI_API_KEY",
        base_url_env="OPENAI_BASE_URL",
        model_env="OPENAI_MODEL",
        default_base_url=None,
        default_model="gpt-4o-mini",
    ),
    "gemini": ProviderDefaults(
        key_env="GEMINI_API_KEY",
        base_url_env="GEMINI_BASE_URL",
        model_env="GEMINI_MODEL",
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-4-hydrogen",
    ),
    "deepseek": ProviderDefaults(
        key_env="DEEPSEEK_API_KEY",
        base_url_env="DEEPSEEK_BASE_URL",
        model_env="DEEPSEEK_MODEL",
        default_base_url="https://api.deepseek.com",
        default_model="deepseek-chat",
    ),
}

PROVIDER_ORDER: tuple[str, ...] = ("openai", "gemini", "deepseek")


@dataclass(frozen=True, slots=True)
class Config:
    bot_token: str
    llm_provider: str
    llm_api_key: str
    llm_base_url: str | None
    llm_model: str
    allowed_chat_ids: frozenset[int]
    db_path: str
    reaction_emoji: str
    debounce_seconds: float
    webapp_url: str | None = None
    webapp_short_name: str | None = None
    webapp_host: str = "127.0.0.1"
    webapp_port: int = 8080


def _parse_allowed_chat_ids(raw: str | None) -> frozenset[int]:
    if not raw:
        return frozenset()
    ids: list[int] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        try:
            ids.append(int(cleaned))
        except ValueError as exc:
            raise ValueError(
                f"Invalid chat ID in ALLOWED_CHAT_IDS: {cleaned!r}"
            ) from exc
    return frozenset(ids)


def _resolve_llm_settings(
    env: Mapping[str, str],
) -> tuple[str, str, str | None, str]:
    provider = env.get("LLM_PROVIDER", "").strip().lower()

    if not provider or provider == "auto":
        selected_provider: str | None = None
        for candidate in PROVIDER_ORDER:
            if env.get(PROVIDER_DEFAULTS[candidate].key_env, "").strip():
                selected_provider = candidate
                break
        if selected_provider is None:
            raise ValueError(
                "Set one of OPENAI_API_KEY, GEMINI_API_KEY, or DEEPSEEK_API_KEY "
                "in environment or .env"
            )
        provider = selected_provider
    elif provider not in PROVIDER_DEFAULTS:
        supported = ", ".join(PROVIDER_ORDER)
        raise ValueError(
            f"Unsupported LLM_PROVIDER={provider!r}. Supported: {supported}"
        )

    defaults = PROVIDER_DEFAULTS[provider]
    api_key = env.get(defaults.key_env, "").strip()
    if not api_key:
        raise ValueError(
            f"{defaults.key_env} is required when LLM_PROVIDER={provider!r}"
        )

    base_url = (
        env.get("LLM_BASE_URL", "").strip()
        or env.get(defaults.base_url_env, "").strip()
        or defaults.default_base_url
    )
    model = (
        env.get("LLM_MODEL", "").strip()
        or env.get(defaults.model_env, "").strip()
        or defaults.default_model
    )

    return provider, api_key, base_url, model


def load_config(
    load_env_file: bool = True,
    env: Mapping[str, str] | None = None,
) -> Config:
    if load_env_file and env is None:
        load_dotenv()

    source = os.environ if env is None else env

    bot_token = source.get("BOT_TOKEN", "").strip()
    if not bot_token:
        raise ValueError("BOT_TOKEN is required in environment or .env")

    llm_provider, llm_api_key, llm_base_url, llm_model = _resolve_llm_settings(source)

    db_path = source.get("DB_PATH", "ideas.db").strip() or "ideas.db"
    reaction_emoji = source.get("REACTION_EMOJI", "👀").strip() or "👀"
    allowed_chat_ids = _parse_allowed_chat_ids(source.get("ALLOWED_CHAT_IDS"))

    raw_debounce = source.get("DEBOUNCE_SECONDS", "12").strip() or "12"
    try:
        debounce_seconds = max(0.0, float(raw_debounce))
    except ValueError as exc:
        raise ValueError(f"Invalid DEBOUNCE_SECONDS: {raw_debounce!r}") from exc

    webapp_url_raw = source.get("WEBAPP_URL", "").strip().rstrip("/")
    webapp_url = webapp_url_raw or None
    webapp_short_name = source.get("WEBAPP_SHORT_NAME", "").strip() or None
    webapp_host = source.get("WEBAPP_HOST", "127.0.0.1").strip() or "127.0.0.1"

    raw_port = source.get("WEBAPP_PORT", "8080").strip() or "8080"
    try:
        webapp_port = max(0, int(raw_port))
    except ValueError as exc:
        raise ValueError(f"Invalid WEBAPP_PORT: {raw_port!r}") from exc

    return Config(
        bot_token=bot_token,
        llm_provider=llm_provider,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        allowed_chat_ids=allowed_chat_ids,
        db_path=db_path,
        reaction_emoji=reaction_emoji,
        debounce_seconds=debounce_seconds,
        webapp_url=webapp_url,
        webapp_short_name=webapp_short_name,
        webapp_host=webapp_host,
        webapp_port=webapp_port,
    )
