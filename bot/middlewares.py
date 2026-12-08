from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

logger = logging.getLogger(__name__)


class AllowedChatsMiddleware(BaseMiddleware):
    def __init__(self, allowed_chat_ids: frozenset[int]) -> None:
        self._allowed_chat_ids = allowed_chat_ids

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if (
            self._allowed_chat_ids
            and isinstance(event, Message)
            and event.chat.id not in self._allowed_chat_ids
        ):
            logger.debug("Ignored message from unauthorized chat_id=%s", event.chat.id)
            return None
        return await handler(event, data)
