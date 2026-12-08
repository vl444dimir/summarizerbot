from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

from openai import AsyncOpenAI

from bot.config import load_config
from bot.db import Database
from bot.llm import ALLOWED_CATEGORIES, LLMService

BATCH_IMPORT_SYSTEM_PROMPT = """Ты — ассистент-аналитик группового чата, который разбирает архив переписки для дневника идей и заметок.
Тебе передают:
1) Список уже сохранённых идей (с их #id).
2) Небольшой контекст предыдущих сообщений (для понимания диалога).
3) Новый блок сообщений из экспорта чата (формат: [YYYY-MM-DD HH:MM:SS] Автор: текст).

Твоя задача — извлечь из НОВОГО блока сообщений все ценные идеи проектов, инсайты, полезные ссылки, рекомендации и задачи.
Обычную болтовню, приветствия, мемы, шутки и дубликаты уже сохранённых идей — игнорируй.

Верни строго JSON-объект вида:
{
  "items": [
    {
      "action": "create",
      "author": "Имя автора",
      "created_at": "YYYY-MM-DD HH:MM:SS",
      "category": "Идея" | "Ссылка" | "Задача" | "Заметка",
      "title": "Короткий заголовок (до 60 символов)",
      "summary": "Суть в 1-2 предложениях на русском языке",
      "tags": ["тег1", "тег2"]
    }
  ]
}

Если в новом блоке развивают или уточняют уже сохранённую идею из списка (#id), можно вернуть элемент с:
  "action": "update", "idea_id": 123, "change_note": "Что добавилось или изменилось"

Если в блоке нет ни одной полезной идеи — верни {"items": []}.
Правила:
- Отвечай ТОЛЬКО валидным JSON без markdown-обёрток.
- tags: 2–4 коротких тега без символа #."""


@dataclass(frozen=True, slots=True)
class ExportedMessage:
    author: str
    text: str
    created_at: str


class _TelegramExportParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.messages: list[ExportedMessage] = []
        self._last_author = "Unknown"

        self._in_message = False
        self._msg_div_depth = 0
        self._is_joined = False

        self._in_from_name = False
        self._from_depth = 0
        self._author_parts: list[str] = []

        self._in_text = False
        self._text_depth = 0
        self._text_parts: list[str] = []

        self._in_link = False
        self._link_href = ""
        self._link_parts: list[str] = []

        self._current_date = ""

    @staticmethod
    def _parse_date(title_attr: str) -> str:
        match = re.search(r"(\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2}:\d{2})", title_attr)
        if not match:
            return ""
        try:
            dt = datetime.strptime(match.group(1), "%d.%m.%Y %H:%M:%S")
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class", "") or ""
        classes = cls.split()

        if tag == "div" and not self._in_message:
            if "message" in classes and "default" in classes:
                self._in_message = True
                self._msg_div_depth = 1
                self._is_joined = "joined" in classes
                self._author_parts = []
                self._text_parts = []
                self._current_date = ""
            return

        if not self._in_message:
            return

        if tag == "div":
            self._msg_div_depth += 1

            if "date" in classes and "details" in classes and not self._current_date:
                title_attr = attr_map.get("title") or ""
                parsed = self._parse_date(title_attr)
                if parsed:
                    self._current_date = parsed

            if "from_name" in classes and not self._in_from_name:
                self._in_from_name = True
                self._from_depth = 1
            elif self._in_from_name:
                self._from_depth += 1

            if "text" in classes and not self._in_text:
                self._in_text = True
                self._text_depth = 1
            elif self._in_text:
                self._text_depth += 1
            return

        if self._in_text:
            if tag == "br":
                self._text_parts.append("\n")
            elif tag == "a":
                self._in_link = True
                self._link_href = (attr_map.get("href") or "").strip()
                self._link_parts = []

    def handle_endtag(self, tag: str) -> None:
        if not self._in_message:
            return

        if tag == "a" and self._in_link:
            link_text = "".join(self._link_parts).strip()
            if (
                self._link_href.startswith(("http://", "https://"))
                and self._link_href not in link_text
            ):
                self._text_parts.append(f"{link_text} ({self._link_href})".strip())
            else:
                self._text_parts.append(link_text)
            self._in_link = False
            self._link_href = ""
            self._link_parts = []
            return

        if tag == "div":
            if self._in_from_name:
                self._from_depth -= 1
                if self._from_depth == 0:
                    self._in_from_name = False

            if self._in_text:
                self._text_depth -= 1
                if self._text_depth == 0:
                    self._in_text = False

            self._msg_div_depth -= 1
            if self._msg_div_depth == 0:
                self._finalize_message()
                self._in_message = False

    def handle_data(self, data: str) -> None:
        if not self._in_message:
            return
        if self._in_from_name:
            self._author_parts.append(data)
        elif self._in_text:
            if self._in_link:
                self._link_parts.append(data)
            else:
                self._text_parts.append(data)

    def _finalize_message(self) -> None:
        raw_author = " ".join("".join(self._author_parts).split()).strip()
        if raw_author:
            author = raw_author
            self._last_author = author
        elif self._is_joined:
            author = self._last_author
        else:
            author = self._last_author

        text = "".join(self._text_parts).strip()
        if not text or text.startswith("/"):
            return

        self.messages.append(
            ExportedMessage(
                author=author,
                text=text,
                created_at=self._current_date,
            )
        )


def parse_telegram_html(path: str | Path) -> list[ExportedMessage]:
    content = Path(path).read_text(encoding="utf-8")
    parser = _TelegramExportParser()
    parser.feed(content)
    parser.close()
    return parser.messages


async def _analyze_batch(
    client: AsyncOpenAI,
    model: str,
    prev_context: list[ExportedMessage],
    batch: list[ExportedMessage],
    recent_saved: list,
) -> list[dict]:
    saved_lines = [
        f"- #{r.id} (v{r.version}) [{r.category}] {r.title}: {r.summary}"
        for r in recent_saved
    ]
    prev_lines = [
        f"[{m.created_at}] {m.author}: {m.text}" for m in prev_context
    ]
    batch_lines = [
        f"[{m.created_at}] {m.author}: {m.text}" for m in batch
    ]

    user_prompt = (
        "Уже сохранённые идеи:\n"
        + ("\n".join(saved_lines) if saved_lines else "(пока пусто)")
        + "\n\nКонтекст перед блоком:\n"
        + ("\n".join(prev_lines) if prev_lines else "(нет)")
        + "\n\nНовый блок сообщений для анализа:\n"
        + "\n".join(batch_lines)
    )

    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            response = await client.chat.completions.create(
                model=model,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": BATCH_IMPORT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw = response.choices[0].message.content or "{}"
            cleaned = LLMService._strip_code_fence(raw)
            data = json.loads(cleaned)
            items = data.get("items", [])
            return items if isinstance(items, list) else []
        except Exception as exc:
            last_exc = exc
            wait = 2.0 * (2**attempt)
            print(f"  [retry {attempt + 1}/4] API error: {exc}. Waiting {wait:.1f}s...")
            await asyncio.sleep(wait)

    raise RuntimeError(f"Batch failed after 4 attempts: {last_exc}")


async def import_files(
    files: list[str],
    chat_id: int,
    batch_size: int,
    delay: float,
) -> None:
    config = load_config()
    db = Database(config.db_path)
    await db.init()

    all_messages: list[ExportedMessage] = []
    for file_path in files:
        parsed = parse_telegram_html(file_path)
        print(f"Parsed {len(parsed)} messages from {file_path}")
        all_messages.extend(parsed)

    if not all_messages:
        print("No text messages found to import.")
        return

    client = AsyncOpenAI(api_key=config.llm_api_key, base_url=config.llm_base_url)
    total_batches = (len(all_messages) + batch_size - 1) // batch_size
    created_count = 0
    updated_count = 0

    for idx in range(0, len(all_messages), batch_size):
        batch_num = idx // batch_size + 1
        batch = all_messages[idx : idx + batch_size]
        prev_context = all_messages[max(0, idx - 5) : idx]
        recent_saved = await db.get_recent_ideas(chat_id, limit=15)

        print(f"Processing batch {batch_num}/{total_batches} ({len(batch)} msgs)...")
        items = await _analyze_batch(
            client=client,
            model=config.llm_model,
            prev_context=prev_context,
            batch=batch,
            recent_saved=recent_saved,
        )

        for item in items:
            if not isinstance(item, dict):
                continue

            action = str(item.get("action", "create")).strip().lower()
            category = str(item.get("category", "")).strip()
            if category not in ALLOWED_CATEGORIES:
                category = "Заметка"

            title = str(item.get("title", "")).strip()
            summary = str(item.get("summary", "")).strip()
            if not title or not summary:
                continue

            author = str(item.get("author", "")).strip() or batch[-1].author
            created_at = str(item.get("created_at", "")).strip() or batch[-1].created_at or None

            raw_tags = item.get("tags", [])
            tags: list[str] = []
            if isinstance(raw_tags, list):
                for t in raw_tags:
                    cleaned_tag = str(t).strip().lstrip("#").strip()
                    if cleaned_tag and cleaned_tag not in tags:
                        tags.append(cleaned_tag)
                    if len(tags) >= 4:
                        break

            raw_text = f"[imported {created_at or ''}] {author}: {summary}"

            if action == "update":
                raw_id = item.get("idea_id")
                idea_id = int(raw_id) if isinstance(raw_id, int) and raw_id > 0 else None
                if idea_id is not None:
                    change_note = str(item.get("change_note", "")).strip() or "Дополнение из архива"
                    new_ver = await db.update_idea(
                        chat_id=chat_id,
                        idea_id=idea_id,
                        author=author,
                        category=category,
                        title=title,
                        summary=summary,
                        tags=tags,
                        change_note=change_note,
                        raw_text=raw_text,
                        created_at=created_at,
                    )
                    if new_ver is not None:
                        updated_count += 1
                        print(f"  [~] Updated #{idea_id} -> v{new_ver}: {title}")
                        continue

            new_id = await db.add_idea(
                chat_id=chat_id,
                author=author,
                category=category,
                title=title,
                summary=summary,
                tags=tags,
                raw_text=raw_text,
                created_at=created_at,
            )
            created_count += 1
            print(f"  [+] Saved #{new_id} [{category}]: {title}")

        if batch_num < total_batches and delay > 0:
            await asyncio.sleep(delay)

    print(
        f"\nDone! Created: {created_count}, Updated: {updated_count}, "
        f"Total messages scanned: {len(all_messages)}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import Telegram Desktop HTML export into summarizerbot ideas.db"
    )
    parser.add_argument("files", nargs="+", help="Path(s) to messages*.html")
    parser.add_argument("--chat-id", type=int, required=True, help="Target Telegram chat_id")
    parser.add_argument("--batch-size", type=int, default=40, help="Messages per LLM batch")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay between batches (sec)")
    args = parser.parse_args()

    asyncio.run(
        import_files(
            files=args.files,
            chat_id=args.chat_id,
            batch_size=args.batch_size,
            delay=args.delay,
        )
    )


if __name__ == "__main__":
    main()
