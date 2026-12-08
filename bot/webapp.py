from __future__ import annotations

import hashlib
import hmac
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl

from aiohttp import web

from bot.config import Config
from bot.db import Database, IdeaRecord

WEBAPP_INDEX_PATH = Path(__file__).resolve().parent.parent / "webapp" / "index.html"


def verify_telegram_init_data(init_data: str, bot_token: str) -> dict[str, str] | None:
    if not init_data or not bot_token:
        return None
    try:
        parsed = dict(parse_qsl(init_data, strict_parsing=True))
    except ValueError:
        return None

    received_hash = parsed.pop("hash", None)
    if not received_hash:
        return None

    data_check_string = "\n".join(
        f"{k}={v}" for k, v in sorted(parsed.items(), key=lambda item: item[0])
    )
    secret_key = hmac.new(
        b"WebAppData",
        bot_token.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    expected_hash = hmac.new(
        secret_key,
        data_check_string.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(expected_hash, received_hash):
        return None
    return parsed


def _format_ideas_txt_export(ideas: list[IdeaRecord]) -> str:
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


def create_webapp(db: Database, config: Config) -> web.Application:
    @web.middleware
    async def auth_middleware(
        request: web.Request,
        handler,
    ) -> web.StreamResponse:
        if request.path.startswith("/api/"):
            init_data = request.headers.get("X-Telegram-Init-Data", "").strip()
            if init_data and verify_telegram_init_data(init_data, config.bot_token) is None:
                return web.json_response({"error": "Invalid Telegram initData"}, status=401)
        return await handler(request)

    app = web.Application(middlewares=[auth_middleware])

    def _parse_chat_id(request: web.Request) -> int:
        raw = request.query.get("chat_id", "").strip()
        try:
            chat_id = int(raw)
        except ValueError as exc:
            raise web.HTTPBadRequest(text="chat_id query parameter is required") from exc
        if config.allowed_chat_ids and chat_id not in config.allowed_chat_ids:
            raise web.HTTPForbidden(text="Chat is not allowed")
        return chat_id

    async def index(_request: web.Request) -> web.Response:
        if not WEBAPP_INDEX_PATH.exists():
            raise web.HTTPNotFound(text="webapp/index.html not found")
        return web.FileResponse(WEBAPP_INDEX_PATH)

    async def api_chats(_request: web.Request) -> web.Response:
        chats = await db.get_chats_summary(config.allowed_chat_ids)
        return web.json_response({"chats": chats})

    async def api_ideas(request: web.Request) -> web.Response:
        chat_id = _parse_chat_id(request)
        query = request.query.get("q", "").strip()
        category = request.query.get("category", "").strip()

        if query:
            ideas = await db.search_ideas(chat_id, query=query, limit=200)
        else:
            ideas = await db.get_recent_ideas(chat_id, limit=200)

        if category and category != "Все":
            ideas = [i for i in ideas if i.category == category]

        return web.json_response({"ideas": [asdict(i) for i in ideas]})

    async def api_history(request: web.Request) -> web.Response:
        chat_id = _parse_chat_id(request)
        raw_id = request.match_info.get("idea_id", "")
        if not raw_id.isdigit() or int(raw_id) <= 0:
            raise web.HTTPBadRequest(text="Invalid idea_id")

        idea, versions = await db.get_idea_history(chat_id, int(raw_id))
        if idea is None:
            raise web.HTTPNotFound(text="Idea not found")

        return web.json_response(
            {
                "idea": asdict(idea),
                "versions": [asdict(v) for v in versions],
            }
        )

    async def api_delete(request: web.Request) -> web.Response:
        chat_id = _parse_chat_id(request)
        raw_id = request.match_info.get("idea_id", "")
        if not raw_id.isdigit() or int(raw_id) <= 0:
            raise web.HTTPBadRequest(text="Invalid idea_id")

        deleted = await db.delete_idea(chat_id, int(raw_id))
        return web.json_response({"deleted": deleted})

    async def api_export(request: web.Request) -> web.Response:
        chat_id = _parse_chat_id(request)
        ideas = await db.get_all_ideas(chat_id)
        txt = _format_ideas_txt_export(ideas)
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return web.Response(
            text=txt,
            content_type="text/plain",
            charset="utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="ideas_{date_str}.txt"'
            },
        )

    app.router.add_get("/", index)
    app.router.add_get("/api/chats", api_chats)
    app.router.add_get("/api/ideas", api_ideas)
    app.router.add_get("/api/ideas/{idea_id}/history", api_history)
    app.router.add_delete("/api/ideas/{idea_id}", api_delete)
    app.router.add_get("/api/export", api_export)
    return app


async def start_webapp_server(
    app: web.Application, host: str, port: int
) -> web.AppRunner:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=port)
    await site.start()
    return runner
