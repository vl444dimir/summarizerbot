from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True, slots=True)
class ContextMessage:
    author: str
    text: str
    timestamp: str
    message_id: int = 0


class ChatContextStore:
    def __init__(self, maxlen: int = 8) -> None:
        self._maxlen = maxlen
        self._windows: dict[int, deque[ContextMessage]] = {}
        self._pending: dict[int, list[ContextMessage]] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    def get_lock(self, chat_id: int) -> asyncio.Lock:
        lock = self._locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[chat_id] = lock
        return lock

    def add_message(
        self,
        chat_id: int,
        author: str,
        text: str,
        message_id: int = 0,
    ) -> list[ContextMessage]:
        window = self._windows.get(chat_id)
        if window is None:
            window = deque(maxlen=self._maxlen)
            self._windows[chat_id] = window

        msg = ContextMessage(
            author=author,
            text=text,
            timestamp=datetime.now(timezone.utc).strftime("%H:%M:%S"),
            message_id=message_id,
        )
        window.append(msg)
        self._pending.setdefault(chat_id, []).append(msg)
        return list(window)

    def pending_count(self, chat_id: int) -> int:
        return len(self._pending.get(chat_id, []))

    def pop_pending(self, chat_id: int) -> list[ContextMessage]:
        batch = self._pending.pop(chat_id, [])
        return list(batch)

    def get_messages(self, chat_id: int) -> list[ContextMessage]:
        window = self._windows.get(chat_id)
        if window is None:
            return []
        return list(window)
