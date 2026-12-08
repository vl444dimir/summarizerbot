from __future__ import annotations

import html
import json
import logging
import re
from dataclasses import dataclass

from openai import AsyncOpenAI

from bot.context import ContextMessage
from bot.db import IdeaRecord

logger = logging.getLogger(__name__)

ALLOWED_CATEGORIES: tuple[str, ...] = ("Идея", "Ссылка", "Задача", "Заметка")

EXTRACTION_SYSTEM_PROMPT = """Ты — ассистент-аналитик группового чата, который ведёт дневник идей и заметок с историей версий.
Тебе передают окно последних сообщений чата (до 8 реплик подряд) и список недавно сохранённых записей с их #id.

Твоя задача:
1. Если в новых сообщениях обычная болтовня, приветствия, мемы, шутки, короткие реакции («ок», «лол», «спасибо») или полный дубликат без новой информации — верни строго:
   {"action": "ignore"}
2. Если в сообщениях есть НОВАЯ идея проекта, инсайт, полезная ссылка, рекомендация или задача (в том числе склеенная из нескольких реплик подряд) — верни строго:
   {
     "action": "create",
     "category": "Идея" | "Ссылка" | "Задача" | "Заметка",
     "title": "Короткий заголовок (до 60 символов)",
     "summary": "Суть в 1-2 предложениях на русском языке",
     "tags": ["тег1", "тег2"]
   }
3. Если в новых сообщениях РАЗВИВАЮТ, УТОЧНЯЮТ, ДОПОЛНЯЮТ или МЕНЯЮТ уже существующую запись из списка недавно сохранённых (указан её #id) — верни строго:
   {
     "action": "update",
     "idea_id": 123,
     "category": "Идея" | "Ссылка" | "Задача" | "Заметка",
     "title": "Актуальный короткий заголовок",
     "summary": "Актуальная полная суть идеи с учётом всех новых уточнений (1-3 предложения)",
     "tags": ["тег1", "тег2"],
     "change_note": "Что именно добавилось или изменилось (1 короткое предложение)"
   }

Правила:
- Отвечай ТОЛЬКО валидным JSON-объектом без markdown-обёрток и пояснений.
- tags: список из 2–4 коротких тегов без символа #."""

DIGEST_SYSTEM_PROMPT = """Ты — редактор дневника идей команды.
На основе переданного списка записей за последние 7 дней составь структурированную сводку на русском языке и верни строго JSON-объект без markdown-обёрток:
{
  "sections": [
    {
      "title": "Название темы или категории",
      "items": [
        {
          "idea_id": 1,
          "title": "Короткий заголовок идеи",
          "author": "@username",
          "summary": "Суть в 1 коротком предложении",
          "next_step": "Конкретный следующий шаг (или пустая строка, если не нужен)"
        }
      ]
    }
  ],
  "takeaways": ["Короткий итог 1", "Короткий итог 2"]
}

Правила:
- Отвечай ТОЛЬКО валидным JSON.
- НЕ используй внутри значений полей символы Markdown (#, **, *, `).
- Пиши кратко, по делу, без воды."""


@dataclass(frozen=True, slots=True)
class ExtractedIdea:
    category: str
    title: str
    summary: str
    tags: list[str]
    action: str = "create"
    idea_id: int | None = None
    change_note: str = ""


class LLMService:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    @staticmethod
    def parse_extraction_response(raw_json: str) -> ExtractedIdea | None:
        cleaned_json = raw_json.strip()
        if cleaned_json.startswith("```"):
            lines = cleaned_json.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned_json = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned_json)
        except json.JSONDecodeError:
            logger.warning("LLM returned invalid JSON: %s", raw_json)
            return None

        if not isinstance(data, dict):
            return None

        action = str(data.get("action", "")).strip().lower()
        if not action:
            if data.get("save") is True:
                action = "create"
            else:
                return None

        if action == "ignore":
            return None
        if action not in ("create", "update"):
            return None

        idea_id: int | None = None
        if action == "update":
            raw_id = data.get("idea_id")
            if isinstance(raw_id, int) and raw_id > 0:
                idea_id = raw_id
            elif isinstance(raw_id, str) and raw_id.strip().isdigit() and int(raw_id.strip()) > 0:
                idea_id = int(raw_id.strip())
            else:
                action = "create"

        category = str(data.get("category", "")).strip()
        if category not in ALLOWED_CATEGORIES:
            category = "Заметка"

        title = str(data.get("title", "")).strip()
        summary = str(data.get("summary", "")).strip()
        if not title or not summary:
            return None

        raw_tags = data.get("tags", [])
        tags: list[str] = []
        if isinstance(raw_tags, list):
            for tag in raw_tags:
                cleaned = str(tag).strip().lstrip("#").strip()
                if cleaned and cleaned not in tags:
                    tags.append(cleaned)
                if len(tags) >= 4:
                    break

        change_note = str(data.get("change_note", "")).strip()

        return ExtractedIdea(
            category=category,
            title=title,
            summary=summary,
            tags=tags,
            action=action,
            idea_id=idea_id,
            change_note=change_note,
        )

    async def extract_idea(
        self,
        messages: list[ContextMessage],
        recent_saved: list[IdeaRecord],
        force_save: bool = False,
    ) -> ExtractedIdea | None:
        window_lines = [
            f"[{m.timestamp}] {m.author}: {m.text}" for m in messages
        ]
        saved_lines = [
            f"- #{r.id} (v{r.version}) [{r.category}] {r.title}: {r.summary}"
            for r in recent_saved
        ]

        user_content = (
            "Недавно сохранённые записи:\n"
            + ("\n".join(saved_lines) if saved_lines else "(пока пусто)")
            + "\n\nОкно последних сообщений чата:\n"
            + "\n".join(window_lines)
        )
        if force_save:
            user_content += (
                "\n\nВАЖНО: Пользователь вручную отметил последнее сообщение командой /save. "
                'НЕ возвращай {"action": "ignore"} — обязательно верни "create" или "update".'
            )

        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

        content = response.choices[0].message.content or ""
        return self.parse_extraction_response(content)

    async def generate_digest(self, ideas: list[IdeaRecord]) -> str:
        lines = [
            (
                f"#{idea.id} (v{idea.version}) [{idea.category}] {idea.title}\n"
                f"Суть: {idea.summary}\n"
                f"Теги: {', '.join(idea.tags) if idea.tags else 'нет'}\n"
                f"Автор: {idea.author} | Дата: {idea.created_at}"
            )
            for idea in ideas
        ]

        user_content = "Записи за последние 7 дней:\n\n" + "\n\n".join(lines)

        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=0.4,
            messages=[
                {"role": "system", "content": DIGEST_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        return (response.choices[0].message.content or "").strip()

    @staticmethod
    def _strip_code_fence(raw_text: str) -> str:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        return cleaned

    @staticmethod
    def _markdown_to_telegram_html(text: str) -> str:
        escaped = html.escape(text.strip())
        lines_out: list[str] = []
        for line in escaped.splitlines():
            heading_match = re.match(r"^\s*#{1,6}\s+(.+)$", line)
            if heading_match:
                content = re.sub(r"\*\*(.+?)\*\*", r"\1", heading_match.group(1).strip())
                lines_out.append(f"<b>{content}</b>")
                continue

            line = re.sub(r"^(\s*)[-*]\s+", r"\1• ", line)
            line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
            line = re.sub(r"`([^`]+)`", r"<code>\1</code>", line)
            lines_out.append(line)
        return "\n".join(lines_out)

    @classmethod
    def format_digest_html(cls, raw_response: str) -> str:
        cleaned = cls._strip_code_fence(raw_response)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return cls._markdown_to_telegram_html(raw_response)

        if not isinstance(data, dict) or not isinstance(data.get("sections"), list):
            return cls._markdown_to_telegram_html(raw_response)

        parts: list[str] = ["📊 <b>Сводка идей за последние 7 дней</b>"]

        for section in data["sections"]:
            if not isinstance(section, dict):
                continue
            sec_title = html.escape(str(section.get("title", "")).strip())
            items = section.get("items", [])
            if not sec_title and not items:
                continue

            sec_lines: list[str] = []
            if sec_title:
                sec_lines.append(f"<b>🔹 {sec_title}</b>")

            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    raw_id = item.get("idea_id")
                    id_prefix = f"#{int(raw_id)} " if isinstance(raw_id, int) and raw_id > 0 else ""
                    title = html.escape(str(item.get("title", "")).strip())
                    author = html.escape(str(item.get("author", "")).strip())
                    summary = html.escape(str(item.get("summary", "")).strip())
                    next_step = html.escape(str(item.get("next_step", "")).strip())

                    author_part = f" <i>({author})</i>" if author else ""
                    if title:
                        sec_lines.append(f"• <b>{id_prefix}{title}</b>{author_part}")
                    if summary:
                        sec_lines.append(f"  {summary}")
                    if next_step:
                        sec_lines.append(f"  ↳ <i>{next_step}</i>")

            if sec_lines:
                parts.append("\n".join(sec_lines))

        takeaways = data.get("takeaways", [])
        if isinstance(takeaways, list):
            clean_takeaways = [
                html.escape(str(t).strip()) for t in takeaways if str(t).strip()
            ]
            if clean_takeaways:
                takeaway_lines = ["<b>📌 Итоги</b>"] + [
                    f"• {t}" for t in clean_takeaways
                ]
                parts.append("\n".join(takeaway_lines))

        return "\n\n".join(parts)

    async def generate_digest_formatted(self, ideas: list[IdeaRecord]) -> str:
        lines = [
            (
                f"#{idea.id} (v{idea.version}) [{idea.category}] {idea.title}\n"
                f"Суть: {idea.summary}\n"
                f"Теги: {', '.join(idea.tags) if idea.tags else 'нет'}\n"
                f"Автор: {idea.author} | Дата: {idea.created_at}"
            )
            for idea in ideas
        ]

        user_content = "Записи за последние 7 дней:\n\n" + "\n\n".join(lines)

        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=0.3,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": DIGEST_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        raw = (response.choices[0].message.content or "").strip()
        return self.format_digest_html(raw)
