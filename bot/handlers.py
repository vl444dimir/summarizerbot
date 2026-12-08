from __future__ import annotations

import asyncio
import html
import logging
from datetime import datetime, timezone

from aiogram import Bot, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ReactionTypeEmoji,
    WebAppInfo,
)

from bot.config import Config
from bot.context import ChatContextStore
from bot.db import Database, IdeaRecord, IdeaVersionRecord
from bot.llm import LLMService

logger = logging.getLogger(__name__)

MAX_MESSAGE_LEN = 4000
MAX_PENDING_BATCH = 6

CATEGORY_ICONS: dict[str, str] = {
    "Идея": "💡",
    "Ссылка": "🔗",
    "Задача": "✅",
    "Заметка": "📝",
}


def _format_author(message: Message) -> str:
    user = message.from_user
    if user is None:
        return "Unknown"
    if user.username:
        return f"@{user.username}"
    return user.full_name or str(user.id)


def _format_idea(idea: IdeaRecord) -> str:
    title = html.escape(idea.title)
    category = html.escape(idea.category)
    summary = html.escape(idea.summary)
    author = html.escape(idea.author)
    ver_label = f" (v{idea.version})" if idea.version > 1 else ""
    icon = CATEGORY_ICONS.get(idea.category, "📝")
    tags = " ".join(f"#{html.escape(t)}" for t in idea.tags)
    tags_line = f"\n🏷 {tags}" if tags else ""
    return (
        f"{icon} <b>#{idea.id}{ver_label} [{category}] {title}</b>\n"
        f"{summary}{tags_line}\n"
        f"<i>{author} • {idea.created_at}</i>"
    )


def _format_version(ver: IdeaVersionRecord) -> str:
    title = html.escape(ver.title)
    category = html.escape(ver.category)
    summary = html.escape(ver.summary)
    note = html.escape(ver.change_note)
    author = html.escape(ver.author)
    icon = CATEGORY_ICONS.get(ver.category, "📝")
    return (
        f"<b>v{ver.version}</b> • <i>{author} • {ver.created_at}</i>\n"
        f"<i>Изменение: {note}</i>\n"
        f"{icon} [{category}] <b>{title}</b>\n"
        f"{summary}"
    )


def _format_ideas_txt(ideas: list[IdeaRecord]) -> str:
    lines: list[str] = [
        f"Дневник идей и заметок (всего записей: {len(ideas)})",
        "=" * 50,
        "",
    ]
    for idea in ideas:
        ver_label = f" (v{idea.version})" if idea.version > 1 else ""
        tags = ", ".join(f"#{t}" for t in idea.tags) if idea.tags else "нет"
        lines.extend(
            [
                f"#{idea.id}{ver_label} [{idea.category}] {idea.title}",
                f"Дата: {idea.created_at} | Автор: {idea.author}",
                f"Теги: {tags}",
                f"Суть: {idea.summary}",
                "-" * 50,
            ]
        )
    return "\n".join(lines)


async def _send_chunked(
    message: Message, blocks: list[str], parse_mode: str | None = "HTML"
) -> None:
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) > MAX_MESSAGE_LEN:
            if current:
                await message.answer(current, parse_mode=parse_mode)
                current = block
            else:
                for i in range(0, len(block), MAX_MESSAGE_LEN):
                    await message.answer(
                        block[i : i + MAX_MESSAGE_LEN], parse_mode=parse_mode
                    )
                current = ""
        else:
            current = candidate
    if current:
        await message.answer(current, parse_mode=parse_mode)


def create_router(
    db: Database,
    context_store: ChatContextStore,
    llm: LLMService,
    config: Config,
) -> Router:
    router = Router()
    debounce_tasks: dict[int, asyncio.Task[None]] = {}

    async def _flush_chat_batch(bot: Bot, chat_id: int, delay: float) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        async with context_store.get_lock(chat_id):
            pending = context_store.pop_pending(chat_id)
            if not pending:
                return

            window = context_store.get_messages(chat_id)
            recent_saved = await db.get_recent_ideas(chat_id, limit=10)

            try:
                extracted = await llm.extract_idea(window, recent_saved)
            except Exception:
                logger.exception("LLM extraction failed for chat_id=%s", chat_id)
                return

            if extracted is None:
                return

            raw_text = "\n".join(f"{m.author}: {m.text}" for m in pending)
            author = pending[-1].author
            target_msg_id = pending[-1].message_id

            if extracted.action == "update" and extracted.idea_id is not None:
                new_ver = await db.update_idea(
                    chat_id=chat_id,
                    idea_id=extracted.idea_id,
                    author=author,
                    category=extracted.category,
                    title=extracted.title,
                    summary=extracted.summary,
                    tags=extracted.tags,
                    change_note=extracted.change_note,
                    raw_text=raw_text,
                )
                if new_ver is not None:
                    log_action = f"Updated idea #{extracted.idea_id} -> v{new_ver}"
                else:
                    idea_id = await db.add_idea(
                        chat_id=chat_id,
                        author=author,
                        category=extracted.category,
                        title=extracted.title,
                        summary=extracted.summary,
                        tags=extracted.tags,
                        raw_text=raw_text,
                    )
                    log_action = f"Saved idea #{idea_id} (fallback from missing #{extracted.idea_id})"
            else:
                idea_id = await db.add_idea(
                    chat_id=chat_id,
                    author=author,
                    category=extracted.category,
                    title=extracted.title,
                    summary=extracted.summary,
                    tags=extracted.tags,
                    raw_text=raw_text,
                )
                log_action = f"Saved idea #{idea_id}"

            if target_msg_id > 0:
                try:
                    await bot.set_message_reaction(
                        chat_id=chat_id,
                        message_id=target_msg_id,
                        reaction=[ReactionTypeEmoji(emoji=config.reaction_emoji)],
                    )
                    logger.info(
                        "%s [%s] %r in chat_id=%s (reaction set)",
                        log_action,
                        extracted.category,
                        extracted.title,
                        chat_id,
                    )
                except TelegramAPIError as exc:
                    logger.info(
                        "%s [%s] %r in chat_id=%s (reaction unavailable: %s)",
                        log_action,
                        extracted.category,
                        extracted.title,
                        chat_id,
                        exc,
                    )

    @router.message(Command("start", "help"))
    async def cmd_help(message: Message) -> None:
        await message.answer(
            "<b>Дневник идей и заметок</b>\n\n"
            "Я тихо читаю сообщения в чате, склеиваю связанные реплики, сохраняю идеи "
            "и веду историю их изменений.\n\n"
            "<b>Команды:</b>\n"
            "/ideas — последние 10 записей\n"
            "/search &lt;слово&gt; — поиск по заголовку, сути и тегам\n"
            "/digest — сводка идей за последние 7 дней\n"
            "/history &lt;id&gt; — история версий идеи\n"
            "/save [текст] — принудительно сохранить мысль (или реплаем)\n"
            "/app — открыть Mini App дневник\n"
            "/export — выгрузить все записи в .txt файл\n"
            "/delete &lt;id&gt; — удалить запись по номеру"
        )

    @router.message(Command("ideas"))
    async def cmd_ideas(message: Message) -> None:
        ideas = await db.get_recent_ideas(message.chat.id, limit=10)
        if not ideas:
            await message.answer("Пока нет сохранённых записей.")
            return
        blocks = [_format_idea(idea) for idea in ideas]
        await _send_chunked(message, blocks)

    @router.message(Command("search"))
    async def cmd_search(message: Message, command: CommandObject) -> None:
        query = (command.args or "").strip()
        if not query:
            await message.answer("Укажите слово для поиска: <code>/search слово</code>")
            return

        ideas = await db.search_ideas(message.chat.id, query=query, limit=20)
        if not ideas:
            await message.answer(
                f"По запросу <code>{html.escape(query)}</code> ничего не найдено."
            )
            return

        blocks = [_format_idea(idea) for idea in ideas]
        await _send_chunked(message, blocks)

    @router.message(Command("export"))
    async def cmd_export(message: Message) -> None:
        ideas = await db.get_all_ideas(message.chat.id)
        if not ideas:
            await message.answer("Пока нет сохранённых записей для выгрузки.")
            return

        txt_content = _format_ideas_txt(ideas)
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        doc = BufferedInputFile(
            txt_content.encode("utf-8"),
            filename=f"ideas_{date_str}.txt",
        )
        await message.answer_document(doc, caption=f"Выгружено записей: {len(ideas)}")

    @router.message(Command("save"))
    async def cmd_save(message: Message, command: CommandObject) -> None:
        reply = message.reply_to_message
        reply_text = (reply.text or reply.caption or "").strip() if reply else ""
        arg_text = (command.args or "").strip()

        parts = [p for p in (reply_text, arg_text) if p]
        if not parts:
            await message.answer(
                "Ответьте командой <code>/save</code> на важное сообщение "
                "или напишите <code>/save текст</code>."
            )
            return

        combined_text = "\n".join(parts)
        author = _format_author(reply) if (reply and reply_text) else _format_author(message)
        target_msg_id = reply.message_id if reply else message.message_id
        chat_id = message.chat.id

        async with context_store.get_lock(chat_id):
            window = context_store.add_message(
                chat_id,
                author=author,
                text=combined_text,
                message_id=target_msg_id,
            )
            context_store.pop_pending(chat_id)
            recent_saved = await db.get_recent_ideas(chat_id, limit=10)

            try:
                extracted = await llm.extract_idea(
                    window, recent_saved, force_save=True
                )
            except Exception:
                logger.exception("LLM force_save failed for chat_id=%s", chat_id)
                return

            if extracted is None:
                return

            if extracted.action == "update" and extracted.idea_id is not None:
                new_ver = await db.update_idea(
                    chat_id=chat_id,
                    idea_id=extracted.idea_id,
                    author=author,
                    category=extracted.category,
                    title=extracted.title,
                    summary=extracted.summary,
                    tags=extracted.tags,
                    change_note=extracted.change_note,
                    raw_text=combined_text,
                )
                if new_ver is None:
                    await db.add_idea(
                        chat_id=chat_id,
                        author=author,
                        category=extracted.category,
                        title=extracted.title,
                        summary=extracted.summary,
                        tags=extracted.tags,
                        raw_text=combined_text,
                    )
            else:
                await db.add_idea(
                    chat_id=chat_id,
                    author=author,
                    category=extracted.category,
                    title=extracted.title,
                    summary=extracted.summary,
                    tags=extracted.tags,
                    raw_text=combined_text,
                )

            if message.bot is not None:
                try:
                    await message.bot.set_message_reaction(
                        chat_id=chat_id,
                        message_id=target_msg_id,
                        reaction=[ReactionTypeEmoji(emoji=config.reaction_emoji)],
                    )
                except TelegramAPIError as exc:
                    logger.info(
                        "Force-saved [%s] %r in chat_id=%s (reaction unavailable: %s)",
                        extracted.category,
                        extracted.title,
                        chat_id,
                        exc,
                    )

    @router.message(Command("app"))
    async def cmd_app(message: Message) -> None:
        if not config.webapp_url:
            await message.answer(
                "Mini App не настроен: укажите <code>WEBAPP_URL</code> в <code>.env</code> "
                "(например, HTTPS-адрес через <code>cloudflared tunnel --url "
                f"http://{config.webapp_host}:{config.webapp_port}</code>)."
            )
            return

        chat_id = message.chat.id
        direct_url = f"{config.webapp_url}/?chat_id={chat_id}"

        if message.chat.type == "private":
            kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="📱 Открыть дневник",
                            web_app=WebAppInfo(url=direct_url),
                        )
                    ]
                ]
            )
            await message.answer("Откройте дневник идей:", reply_markup=kb)
            return

        url = direct_url
        if config.webapp_short_name and message.bot is not None:
            me = await message.bot.get_me()
            if me.username:
                url = f"https://t.me/{me.username}/{config.webapp_short_name}?startapp={chat_id}"

        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="📱 Открыть дневник идей", url=url)]
            ]
        )
        await message.answer("Дневник идей этого чата:", reply_markup=kb)

    @router.message(Command("history"))
    async def cmd_history(message: Message, command: CommandObject) -> None:
        arg = (command.args or "").strip()
        if not arg.isdigit() or int(arg) <= 0:
            await message.answer("Укажите корректный номер: <code>/history id</code>")
            return

        idea_id = int(arg)
        idea, versions = await db.get_idea_history(message.chat.id, idea_id)
        if idea is None:
            await message.answer(f"Запись <b>#{idea_id}</b> не найдена в этом чате.")
            return

        header = f"<b>История идеи #{idea.id}</b> (всего версий: {len(versions)})"
        blocks = [header] + [_format_version(v) for v in versions]
        await _send_chunked(message, blocks)

    @router.message(Command("digest"))
    async def cmd_digest(message: Message) -> None:
        ideas = await db.get_ideas_last_days(message.chat.id, days=7)
        if not ideas:
            await message.answer("За последние 7 дней записей не найдено.")
            return

        try:
            digest_html = await llm.generate_digest_formatted(ideas)
        except Exception:
            logger.exception("Failed to generate digest for chat_id=%s", message.chat.id)
            await message.answer("Не удалось сгенерировать сводку. Попробуйте позже.")
            return

        if not digest_html:
            await message.answer("Не удалось сформировать сводку.")
            return

        try:
            await _send_chunked(message, [digest_html], parse_mode="HTML")
        except TelegramAPIError:
            logger.warning("HTML parse failed for digest, falling back to plain text", exc_info=True)
            await _send_chunked(message, [digest_html], parse_mode=None)

    @router.message(Command("delete"))
    async def cmd_delete(message: Message, command: CommandObject) -> None:
        arg = (command.args or "").strip()
        if not arg.isdigit() or int(arg) <= 0:
            await message.answer("Укажите корректный номер: <code>/delete id</code>")
            return

        idea_id = int(arg)
        deleted = await db.delete_idea(message.chat.id, idea_id)
        if deleted:
            await message.answer(f"Запись <b>#{idea_id}</b> удалена.")
        else:
            await message.answer(f"Запись <b>#{idea_id}</b> не найдена в этом чате.")

    @router.message()
    async def handle_message(message: Message) -> None:
        if message.from_user and message.from_user.is_bot:
            return

        text = (message.text or message.caption or "").strip()
        if not text or text.startswith("/"):
            return

        if message.bot is None:
            return

        chat_id = message.chat.id
        author = _format_author(message)

        context_store.add_message(
            chat_id,
            author=author,
            text=text,
            message_id=message.message_id,
        )

        prev_task = debounce_tasks.get(chat_id)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()

        delay = (
            0.0
            if context_store.pending_count(chat_id) >= MAX_PENDING_BATCH
            else config.debounce_seconds
        )
        debounce_tasks[chat_id] = asyncio.create_task(
            _flush_chat_batch(message.bot, chat_id, delay)
        )

    return router
