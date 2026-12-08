from __future__ import annotations

import hashlib
import hmac
import os
import tempfile
import unittest
from types import SimpleNamespace
from urllib.parse import urlencode

from aiogram.types import Message
from aiohttp.test_utils import TestClient, TestServer

from bot.config import load_config
from bot.context import ChatContextStore
from bot.db import Database
from bot.handlers import _format_ideas_txt
from bot.llm import LLMService
from bot.middlewares import AllowedChatsMiddleware
from bot.webapp import create_webapp, verify_telegram_init_data
from import_history import parse_telegram_html


class TestConfig(unittest.TestCase):
    def test_autodetect_gemini_and_deepseek(self) -> None:
        gemini_cfg = load_config(
            load_env_file=False,
            env={"BOT_TOKEN": "tg-token", "GEMINI_API_KEY": "gem-key"},
        )
        self.assertEqual(gemini_cfg.llm_provider, "gemini")
        self.assertEqual(gemini_cfg.llm_api_key, "gem-key")
        self.assertEqual(
            gemini_cfg.llm_base_url,
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        self.assertEqual(gemini_cfg.llm_model, "gemini-4-hydrogen")

        deepseek_cfg = load_config(
            load_env_file=False,
            env={"BOT_TOKEN": "tg-token", "DEEPSEEK_API_KEY": "ds-key"},
        )
        self.assertEqual(deepseek_cfg.llm_provider, "deepseek")
        self.assertEqual(deepseek_cfg.llm_api_key, "ds-key")
        self.assertEqual(deepseek_cfg.llm_base_url, "https://api.deepseek.com")
        self.assertEqual(deepseek_cfg.llm_model, "deepseek-chat")

    def test_explicit_provider_and_model_override(self) -> None:
        cfg = load_config(
            load_env_file=False,
            env={
                "BOT_TOKEN": "tg-token",
                "OPENAI_API_KEY": "oa-key",
                "DEEPSEEK_API_KEY": "ds-key",
                "LLM_PROVIDER": "deepseek",
                "DEEPSEEK_MODEL": "deepseek-reasoner",
                "LLM_MODEL": "custom-model",
            },
        )
        self.assertEqual(cfg.llm_provider, "deepseek")
        self.assertEqual(cfg.llm_api_key, "ds-key")
        self.assertEqual(cfg.llm_model, "custom-model")
        self.assertEqual(cfg.debounce_seconds, 12.0)

    def test_debounce_seconds_override(self) -> None:
        cfg = load_config(
            load_env_file=False,
            env={
                "BOT_TOKEN": "tg-token",
                "OPENAI_API_KEY": "oa-key",
                "DEBOUNCE_SECONDS": "15",
            },
        )
        self.assertEqual(cfg.debounce_seconds, 15.0)

    def test_missing_or_invalid_provider_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_config(load_env_file=False, env={"BOT_TOKEN": "tg-token"})

        with self.assertRaises(ValueError):
            load_config(
                load_env_file=False,
                env={
                    "BOT_TOKEN": "tg-token",
                    "OPENAI_API_KEY": "oa-key",
                    "LLM_PROVIDER": "unknown",
                },
            )


class TestContextStore(unittest.TestCase):
    def test_keeps_last_8_messages_per_chat(self) -> None:
        store = ChatContextStore(maxlen=8)
        for i in range(1, 11):
            store.add_message(chat_id=100, author="user", text=f"msg {i}")
        store.add_message(chat_id=200, author="other", text="only one")

        msgs_100 = store.get_messages(100)
        msgs_200 = store.get_messages(200)

        self.assertEqual(len(msgs_100), 8)
        self.assertEqual([m.text for m in msgs_100], [f"msg {i}" for i in range(3, 11)])
        self.assertEqual(len(msgs_200), 1)
        self.assertEqual(msgs_200[0].text, "only one")

    def test_pending_batch(self) -> None:
        store = ChatContextStore(maxlen=8)
        store.add_message(chat_id=100, author="u1", text="first", message_id=1)
        store.add_message(chat_id=100, author="u1", text="second", message_id=2)
        self.assertEqual(store.pending_count(100), 2)

        batch = store.pop_pending(100)
        self.assertEqual([m.text for m in batch], ["first", "second"])
        self.assertEqual([m.message_id for m in batch], [1, 2])
        self.assertEqual(store.pending_count(100), 0)


class TestLLMParser(unittest.TestCase):
    def test_parse_save_false(self) -> None:
        self.assertIsNone(LLMService.parse_extraction_response('{"save": false}'))

    def test_parse_valid_idea(self) -> None:
        raw = (
            '{"save": true, "category": "Идея", "title": "Бот-дневник", '
            '"summary": "Сохраняет идеи из чата.", "tags": ["#ai", "telegram", "bot", "notes", "extra"]}'
        )
        idea = LLMService.parse_extraction_response(raw)
        self.assertIsNotNone(idea)
        assert idea is not None
        self.assertEqual(idea.category, "Идея")
        self.assertEqual(idea.title, "Бот-дневник")
        self.assertEqual(idea.tags, ["ai", "telegram", "bot", "notes"])

    def test_parse_unknown_category_fallback(self) -> None:
        raw = (
            '{"save": true, "category": "Другое", "title": "Заголовок", '
            '"summary": "Описание", "tags": ["тег1"]}'
        )
        idea = LLMService.parse_extraction_response(raw)
        self.assertIsNotNone(idea)
        assert idea is not None
        self.assertEqual(idea.category, "Заметка")

    def test_parse_markdown_fenced_json(self) -> None:
        raw = '```json\n{"save": true, "category": "Ссылка", "title": "Доки", "summary": "Полезная ссылка.", "tags": ["docs"]}\n```'
        idea = LLMService.parse_extraction_response(raw)
        self.assertIsNotNone(idea)
        assert idea is not None
        self.assertEqual(idea.category, "Ссылка")
        self.assertEqual(idea.title, "Доки")

    def test_parse_action_ignore_and_update(self) -> None:
        self.assertIsNone(LLMService.parse_extraction_response('{"action": "ignore"}'))

        raw_update = (
            '{"action": "update", "idea_id": 42, "category": "Идея", '
            '"title": "Бот v2", "summary": "Добавлена история версий.", '
            '"tags": ["git", "bot"], "change_note": "Добавили версионирование"}'
        )
        idea = LLMService.parse_extraction_response(raw_update)
        self.assertIsNotNone(idea)
        assert idea is not None
        self.assertEqual(idea.action, "update")
        self.assertEqual(idea.idea_id, 42)
        self.assertEqual(idea.change_note, "Добавили версионирование")

    def test_format_digest_html_json_and_markdown_fallback(self) -> None:
        raw_json = (
            '{"sections": [{"title": "Инструменты", "items": ['
            '{"idea_id": 1, "title": "Парсер <script>", "author": "@alice", '
            '"summary": "Сбор цен.", "next_step": "Выбрать сайты"}'
            ']}], "takeaways": ["Итого 1 идея"]}'
        )
        formatted = LLMService.format_digest_html(raw_json)
        self.assertIn("<b>Сводка идей за последние 7 дней</b>", formatted)
        self.assertIn("<b>🔹 Инструменты</b>", formatted)
        self.assertIn("<b>#1 Парсер &lt;script&gt;</b> <i>(@alice)</i>", formatted)
        self.assertIn("↳ <i>Выбрать сайты</i>", formatted)
        self.assertIn("<b>📌 Итоги</b>", formatted)
        self.assertNotIn("##", formatted)
        self.assertNotIn("**", formatted)

        md_fallback = LLMService.format_digest_html("## Заголовок\n- **Пункт** `код`")
        self.assertIn("<b>Заголовок</b>", md_fallback)
        self.assertIn("• <b>Пункт</b> <code>код</code>", md_fallback)


class TestDatabase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.db = Database(self.db_path)
        await self.db.init()

    async def asyncTearDown(self) -> None:
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    async def test_crud_and_cyrillic_search(self) -> None:
        for i in range(12):
            await self.db.add_idea(
                chat_id=1,
                author="@alice",
                category="Идея",
                title=f"Идея номер {i}",
                summary="Тестовое описание на русском",
                tags=["python", "бот"],
                raw_text=f"raw {i}",
            )

        recent = await self.db.get_recent_ideas(chat_id=1, limit=10)
        self.assertEqual(len(recent), 10)
        self.assertEqual(recent[0].title, "Идея номер 11")

        found = await self.db.search_ideas(chat_id=1, query="ИДЕЯ")
        self.assertEqual(len(found), 12)

        last_7 = await self.db.get_ideas_last_days(chat_id=1, days=7)
        self.assertEqual(len(last_7), 12)

        all_ideas = await self.db.get_all_ideas(chat_id=1)
        self.assertEqual(len(all_ideas), 12)
        txt = _format_ideas_txt(all_ideas)
        self.assertIn("всего записей: 12", txt)
        self.assertIn("Идея номер 0", txt)

        first_id = recent[-1].id
        new_ver = await self.db.update_idea(
            chat_id=1,
            idea_id=first_id,
            author="@bob",
            category="Идея",
            title="Идея номер 0 (обновлено)",
            summary="Дополненное описание",
            tags=["python", "бот", "git"],
            change_note="Добавили детали",
            raw_text="дополнение",
        )
        self.assertEqual(new_ver, 2)

        idea, history = await self.db.get_idea_history(chat_id=1, idea_id=first_id)
        self.assertIsNotNone(idea)
        assert idea is not None
        self.assertEqual(idea.version, 2)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].version, 1)
        self.assertEqual(history[1].version, 2)
        self.assertEqual(history[1].change_note, "Добавили детали")

        self.assertFalse(await self.db.delete_idea(chat_id=999, idea_id=first_id))
        self.assertTrue(await self.db.delete_idea(chat_id=1, idea_id=first_id))
        deleted_idea, deleted_history = await self.db.get_idea_history(chat_id=1, idea_id=first_id)
        self.assertIsNone(deleted_idea)
        self.assertEqual(deleted_history, [])


class TestMiddleware(unittest.IsolatedAsyncioTestCase):
    async def test_allowed_chats_filtering(self) -> None:
        mw = AllowedChatsMiddleware(frozenset({100}))
        called: list[int] = []

        async def handler(event, data):
            called.append(event.chat.id)
            return "ok"

        allowed_msg = Message.model_construct(chat=SimpleNamespace(id=100))
        blocked_msg = Message.model_construct(chat=SimpleNamespace(id=200))

        res1 = await mw(handler, allowed_msg, {})
        res2 = await mw(handler, blocked_msg, {})

        self.assertEqual(res1, "ok")
        self.assertIsNone(res2)
        self.assertEqual(called, [100])


class TestTelegramExportParser(unittest.TestCase):
    def test_parse_telegram_html_with_joined_and_links(self) -> None:
        sample_html = """
        <div class="history">
          <div class="message default clearfix" id="message1">
            <div class="body">
              <div class="pull_right date details" title="09.09.2026 16:45:12 UTC+05:00">16:45</div>
              <div class="from_name">Макс Поляков</div>
              <div class="text">Смотрите <a href="https://example.com/doc">документацию</a><br>Очень полезно</div>
            </div>
          </div>
          <div class="message default clearfix joined" id="message2">
            <div class="body">
              <div class="pull_right date details" title="09.09.2026 16:46:00 UTC+05:00">16:46</div>
              <div class="text">И вот вторая мысль</div>
            </div>
          </div>
        </div>
        """
        fd, path = tempfile.mkstemp(suffix=".html")
        os.close(fd)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(sample_html)
            msgs = parse_telegram_html(path)
        finally:
            os.remove(path)

        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0].author, "Макс Поляков")
        self.assertEqual(msgs[0].created_at, "2026-09-09 16:45:12")
        self.assertEqual(msgs[0].text, "Смотрите документацию (https://example.com/doc)\nОчень полезно")
        self.assertEqual(msgs[1].author, "Макс Поляков")
        self.assertEqual(msgs[1].text, "И вот вторая мысль")


class TestWebApp(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.db = Database(self.db_path)
        await self.db.init()
        self.idea_id = await self.db.add_idea(
            chat_id=-500,
            author="@alice",
            category="Идея",
            title="Мини-апп",
            summary="Обернуть дневник в Mini App.",
            tags=["webapp", "tg"],
            raw_text="raw",
        )
        cfg = load_config(
            load_env_file=False,
            env={"BOT_TOKEN": "123:ABC", "OPENAI_API_KEY": "sk-test"},
        )
        self.client = TestClient(TestServer(create_webapp(self.db, cfg)))
        await self.client.start_server()

    async def asyncTearDown(self) -> None:
        await self.client.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_verify_telegram_init_data(self) -> None:
        token = "123:ABC"
        params = {"auth_date": "1700000000", "query_id": "AAH", "user": '{"id":1}'}
        check_str = "\n".join(f"{k}={v}" for k, v in sorted(params.items()))
        secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
        params["hash"] = hmac.new(secret, check_str.encode(), hashlib.sha256).hexdigest()
        init_data = urlencode(params)

        self.assertIsNotNone(verify_telegram_init_data(init_data, token))
        self.assertIsNone(verify_telegram_init_data(init_data + "tamper", token))

    async def test_webapp_endpoints(self) -> None:
        resp_index = await self.client.get("/")
        self.assertEqual(resp_index.status, 200)

        resp_chats = await self.client.get("/api/chats")
        self.assertEqual(resp_chats.status, 200)
        chats_data = await resp_chats.json()
        self.assertEqual(chats_data["chats"], [{"chat_id": -500, "count": 1}])

        resp_ideas = await self.client.get("/api/ideas?chat_id=-500")
        self.assertEqual(resp_ideas.status, 200)
        ideas_data = await resp_ideas.json()
        self.assertEqual(len(ideas_data["ideas"]), 1)
        self.assertEqual(ideas_data["ideas"][0]["title"], "Мини-апп")

        resp_hist = await self.client.get(f"/api/ideas/{self.idea_id}/history?chat_id=-500")
        self.assertEqual(resp_hist.status, 200)
        hist_data = await resp_hist.json()
        self.assertEqual(len(hist_data["versions"]), 1)

        resp_export = await self.client.get("/api/export?chat_id=-500")
        self.assertEqual(resp_export.status, 200)
        self.assertIn("Мини-апп", await resp_export.text())

        resp_del = await self.client.delete(f"/api/ideas/{self.idea_id}?chat_id=-500")
        self.assertEqual(resp_del.status, 200)
        self.assertEqual((await resp_del.json())["deleted"], True)


if __name__ == "__main__":
    unittest.main()
