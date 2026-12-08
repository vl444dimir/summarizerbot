from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand

from bot.config import load_config
from bot.context import ChatContextStore
from bot.db import Database
from bot.handlers import create_router
from bot.llm import LLMService
from bot.middlewares import AllowedChatsMiddleware
from bot.webapp import create_webapp, start_webapp_server


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    config = load_config()
    db = Database(config.db_path)
    await db.init()

    context_store = ChatContextStore(maxlen=8)
    llm = LLMService(
        api_key=config.llm_api_key,
        model=config.llm_model,
        base_url=config.llm_base_url,
    )

    bot = Bot(
        token=config.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.message.outer_middleware(AllowedChatsMiddleware(config.allowed_chat_ids))
    dp.include_router(create_router(db=db, context_store=context_store, llm=llm, config=config))

    try:
        await bot.set_my_commands(
            [
                BotCommand(command="ideas", description="Последние 10 записей"),
                BotCommand(command="search", description="Поиск по заголовку, сути и тегам"),
                BotCommand(command="digest", description="Сводка идей за 7 дней"),
                BotCommand(command="history", description="История версий идеи (/history id)"),
                BotCommand(command="save", description="Принудительно сохранить важное сообщение"),
                BotCommand(command="app", description="Открыть Mini App дневник"),
                BotCommand(command="export", description="Выгрузить все идеи в .txt файл"),
                BotCommand(command="delete", description="Удалить запись (/delete id)"),
                BotCommand(command="help", description="Справка по командам"),
            ]
        )
    except Exception:
        logging.warning("Failed to register bot commands menu", exc_info=True)

    webapp_runner = None
    if config.webapp_port > 0:
        webapp = create_webapp(db=db, config=config)
        webapp_runner = await start_webapp_server(
            webapp, host=config.webapp_host, port=config.webapp_port
        )
        logging.info(
            "Mini App server listening on http://%s:%s",
            config.webapp_host,
            config.webapp_port,
        )

    logging.info(
        "Bot started. LLM: %s (%s) | Allowed chats: %s",
        config.llm_provider,
        config.llm_model,
        set(config.allowed_chat_ids) or "ALL",
    )
    try:
        await dp.start_polling(bot)
    finally:
        if webapp_runner is not None:
            await webapp_runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
