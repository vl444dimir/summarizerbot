from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import aiosqlite


@dataclass(frozen=True, slots=True)
class IdeaRecord:
    id: int
    chat_id: int
    author: str
    category: str
    title: str
    summary: str
    tags: list[str]
    raw_text: str
    created_at: str
    version: int = 1


@dataclass(frozen=True, slots=True)
class IdeaVersionRecord:
    id: int
    idea_id: int
    chat_id: int
    version: int
    author: str
    category: str
    title: str
    summary: str
    tags: list[str]
    change_note: str
    raw_text: str
    created_at: str


class Database:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self._db_path)
        conn.row_factory = aiosqlite.Row
        await conn.create_function(
            "py_lower",
            1,
            lambda s: s.lower() if s is not None else "",
        )
        return conn

    async def init(self) -> None:
        conn = await self._connect()
        try:
            await conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ideas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    author TEXT NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ideas_chat_created
                    ON ideas(chat_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS idea_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idea_id INTEGER NOT NULL,
                    chat_id INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    author TEXT NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    change_note TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (idea_id) REFERENCES ideas(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_idea_versions_idea
                    ON idea_versions(idea_id, version ASC);
                """
            )
            await conn.commit()
        finally:
            await conn.close()

    @staticmethod
    def _parse_tags(raw_tags: str) -> list[str]:
        try:
            parsed = json.loads(raw_tags)
            return [str(t) for t in parsed] if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []

    @classmethod
    def _row_to_record(cls, row: aiosqlite.Row) -> IdeaRecord:
        version = int(row["version"]) if "version" in row.keys() else 1
        return IdeaRecord(
            id=int(row["id"]),
            chat_id=int(row["chat_id"]),
            author=str(row["author"]),
            category=str(row["category"]),
            title=str(row["title"]),
            summary=str(row["summary"]),
            tags=cls._parse_tags(row["tags"]),
            raw_text=str(row["raw_text"]),
            created_at=str(row["created_at"]),
            version=version,
        )

    @classmethod
    def _row_to_version_record(cls, row: aiosqlite.Row) -> IdeaVersionRecord:
        return IdeaVersionRecord(
            id=int(row["id"]),
            idea_id=int(row["idea_id"]),
            chat_id=int(row["chat_id"]),
            version=int(row["version"]),
            author=str(row["author"]),
            category=str(row["category"]),
            title=str(row["title"]),
            summary=str(row["summary"]),
            tags=cls._parse_tags(row["tags"]),
            change_note=str(row["change_note"]),
            raw_text=str(row["raw_text"]),
            created_at=str(row["created_at"]),
        )

    async def add_idea(
        self,
        chat_id: int,
        author: str,
        category: str,
        title: str,
        summary: str,
        tags: list[str],
        raw_text: str,
        created_at: str | None = None,
    ) -> int:
        ts = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        tags_json = json.dumps(tags, ensure_ascii=False)

        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                INSERT INTO ideas (
                    chat_id, author, category, title, summary, tags, raw_text, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (chat_id, author, category, title, summary, tags_json, raw_text, ts),
            )
            idea_id = int(cursor.lastrowid)
            await conn.execute(
                """
                INSERT INTO idea_versions (
                    idea_id, chat_id, version, author, category, title, summary,
                    tags, change_note, raw_text, created_at
                )
                VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idea_id,
                    chat_id,
                    author,
                    category,
                    title,
                    summary,
                    tags_json,
                    "Первоначальная версия",
                    raw_text,
                    ts,
                ),
            )
            await conn.commit()
            return idea_id
        finally:
            await conn.close()

    async def update_idea(
        self,
        chat_id: int,
        idea_id: int,
        author: str,
        category: str,
        title: str,
        summary: str,
        tags: list[str],
        change_note: str,
        raw_text: str,
        created_at: str | None = None,
    ) -> int | None:
        now = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        tags_json = json.dumps(tags, ensure_ascii=False)
        note = change_note.strip() or "Обновление идеи"

        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, author, category, title, summary, tags, raw_text, created_at
                FROM ideas
                WHERE id = ? AND chat_id = ?
                """,
                (idea_id, chat_id),
            )
            existing = await cursor.fetchone()
            if existing is None:
                return None

            ver_cursor = await conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM idea_versions WHERE idea_id = ? AND chat_id = ?",
                (idea_id, chat_id),
            )
            ver_row = await ver_cursor.fetchone()
            max_ver = int(ver_row["max_ver"]) if ver_row is not None else 0

            if max_ver == 0:
                await conn.execute(
                    """
                    INSERT INTO idea_versions (
                        idea_id, chat_id, version, author, category, title, summary,
                        tags, change_note, raw_text, created_at
                    )
                    VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        idea_id,
                        chat_id,
                        existing["author"],
                        existing["category"],
                        existing["title"],
                        existing["summary"],
                        existing["tags"],
                        "Первоначальная версия",
                        existing["raw_text"],
                        existing["created_at"],
                    ),
                )
                max_ver = 1

            next_version = max_ver + 1

            await conn.execute(
                """
                UPDATE ideas
                SET category = ?, title = ?, summary = ?, tags = ?, raw_text = ?
                WHERE id = ? AND chat_id = ?
                """,
                (category, title, summary, tags_json, raw_text, idea_id, chat_id),
            )
            await conn.execute(
                """
                INSERT INTO idea_versions (
                    idea_id, chat_id, version, author, category, title, summary,
                    tags, change_note, raw_text, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idea_id,
                    chat_id,
                    next_version,
                    author,
                    category,
                    title,
                    summary,
                    tags_json,
                    note,
                    raw_text,
                    now,
                ),
            )
            await conn.commit()
            return next_version
        finally:
            await conn.close()

    async def get_idea_history(
        self, chat_id: int, idea_id: int
    ) -> tuple[IdeaRecord | None, list[IdeaVersionRecord]]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, author, category, title, summary, tags, raw_text, created_at,
                       COALESCE((SELECT MAX(v.version) FROM idea_versions v WHERE v.idea_id = ideas.id), 1) AS version
                FROM ideas
                WHERE id = ? AND chat_id = ?
                """,
                (idea_id, chat_id),
            )
            idea_row = await cursor.fetchone()
            if idea_row is None:
                return None, []

            idea = self._row_to_record(idea_row)

            ver_cursor = await conn.execute(
                """
                SELECT id, idea_id, chat_id, version, author, category, title, summary,
                       tags, change_note, raw_text, created_at
                FROM idea_versions
                WHERE idea_id = ? AND chat_id = ?
                ORDER BY version ASC
                """,
                (idea_id, chat_id),
            )
            ver_rows = await ver_cursor.fetchall()
            versions = [self._row_to_version_record(r) for r in ver_rows]

            if not versions:
                versions = [
                    IdeaVersionRecord(
                        id=0,
                        idea_id=idea.id,
                        chat_id=idea.chat_id,
                        version=1,
                        author=idea.author,
                        category=idea.category,
                        title=idea.title,
                        summary=idea.summary,
                        tags=idea.tags,
                        change_note="Первоначальная версия",
                        raw_text=idea.raw_text,
                        created_at=idea.created_at,
                    )
                ]

            return idea, versions
        finally:
            await conn.close()

    async def get_chats_summary(
        self, allowed_chat_ids: frozenset[int] = frozenset()
    ) -> list[dict[str, int]]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT chat_id, COUNT(*) AS cnt
                FROM ideas
                GROUP BY chat_id
                ORDER BY cnt DESC
                """
            )
            rows = await cursor.fetchall()
            result: list[dict[str, int]] = []
            for row in rows:
                cid = int(row["chat_id"])
                if allowed_chat_ids and cid not in allowed_chat_ids:
                    continue
                result.append({"chat_id": cid, "count": int(row["cnt"])})
            return result
        finally:
            await conn.close()

    async def get_all_ideas(self, chat_id: int) -> list[IdeaRecord]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, author, category, title, summary, tags, raw_text, created_at,
                       COALESCE((SELECT MAX(v.version) FROM idea_versions v WHERE v.idea_id = ideas.id), 1) AS version
                FROM ideas
                WHERE chat_id = ?
                ORDER BY created_at ASC, id ASC
                """,
                (chat_id,),
            )
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]
        finally:
            await conn.close()

    async def get_recent_ideas(self, chat_id: int, limit: int = 10) -> list[IdeaRecord]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, author, category, title, summary, tags, raw_text, created_at,
                       COALESCE((SELECT MAX(v.version) FROM idea_versions v WHERE v.idea_id = ideas.id), 1) AS version
                FROM ideas
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            )
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]
        finally:
            await conn.close()

    async def search_ideas(
        self, chat_id: int, query: str, limit: int = 20
    ) -> list[IdeaRecord]:
        pattern = f"%{query.strip().lower()}%"
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, author, category, title, summary, tags, raw_text, created_at,
                       COALESCE((SELECT MAX(v.version) FROM idea_versions v WHERE v.idea_id = ideas.id), 1) AS version
                FROM ideas
                WHERE chat_id = ?
                  AND (
                      py_lower(title) LIKE ?
                      OR py_lower(summary) LIKE ?
                      OR py_lower(tags) LIKE ?
                  )
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, pattern, pattern, pattern, limit),
            )
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]
        finally:
            await conn.close()

    async def get_ideas_last_days(
        self, chat_id: int, days: int = 7
    ) -> list[IdeaRecord]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, author, category, title, summary, tags, raw_text, created_at,
                       COALESCE((SELECT MAX(v.version) FROM idea_versions v WHERE v.idea_id = ideas.id), 1) AS version
                FROM ideas
                WHERE chat_id = ? AND created_at >= ?
                ORDER BY created_at ASC, id ASC
                """,
                (chat_id, cutoff),
            )
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]
        finally:
            await conn.close()

    async def delete_idea(self, chat_id: int, idea_id: int) -> bool:
        conn = await self._connect()
        try:
            await conn.execute(
                "DELETE FROM idea_versions WHERE idea_id = ? AND chat_id = ?",
                (idea_id, chat_id),
            )
            cursor = await conn.execute(
                "DELETE FROM ideas WHERE id = ? AND chat_id = ?",
                (idea_id, chat_id),
            )
            await conn.commit()
            return cursor.rowcount > 0
        finally:
            await conn.close()
