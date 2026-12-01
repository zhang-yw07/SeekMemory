"""D2 回归：意图判定只对整句寒暄或纯时间问题关召回。

旧行为（本文件锁定其反面）：
- 含「帮我 / 算一下」等操作词且不超过 40 字 → ``none``，整条召回链路被跳过；
- 以「几点 / 几号」开头的复合句 → ``none``，后面的实义问题被忽略。

新契约：
1. ``none`` 只留给整句寒暄或纯时间问题（复用 ``gate.is_clock_query``）；
2. 带操作词、或时间词开头但仍有实义内容的句子照常进入检索；
3. 纯寒暄 / 纯时间问题的护栏不放松。
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.artifact import Lineage, make  # noqa: E402
from core.graph import Graph  # noqa: E402
from core.source import Source  # noqa: E402
from recall.intent import intent_of  # noqa: E402
from recall.pipeline import build_block  # noqa: E402
from store import open_store  # noqa: E402
from store.cache import Cache  # noqa: E402


class IntentBoundaryTest(unittest.TestCase):
    """意图层：哪些句子该关召回，哪些不该。"""

    def test_task_framed_question_still_searches(self) -> None:
        """「帮我算一下…」是回忆问题，不是闲聊，必须进入检索。"""
        for text in ("帮我算一下这个月生活费花了多少",
                     "给我查一下我上次说的那家公司"):
            with self.subTest(text=text):
                self.assertNotEqual(intent_of(text), "none", text)

    def test_operation_task_is_not_silently_skipped(self) -> None:
        """操作词不再单独构成 none；是否注入交给证据闸门。"""
        for text in ("帮我写个匹配手机号的正则", "帮我翻译一下这段话"):
            with self.subTest(text=text):
                self.assertNotEqual(intent_of(text), "none", text)

    def test_clock_prefix_with_content_still_searches(self) -> None:
        """时间词开头但后面有实义内容时，不能整句被判成纯时间问题。"""
        for text in ("几点了，我该吃药了吗", "今天几号，我该交房租了吗"):
            with self.subTest(text=text):
                self.assertNotEqual(intent_of(text), "none", text)

    def test_greeting_stays_none(self) -> None:
        """整句寒暄仍然关召回。"""
        for text in ("在吗", "早", "晚安", "吃了吗", "嗯", "哈哈", "你好"):
            with self.subTest(text=text):
                self.assertEqual(intent_of(text), "none", text)

    def test_pure_clock_stays_none(self) -> None:
        """纯时间问题仍然关召回。"""
        for text in ("今天几号", "现在几点", "今天星期几", "几号了", "今天什么日子"):
            with self.subTest(text=text):
                self.assertEqual(intent_of(text), "none", text)

    def test_recall_and_mood_stay_loose(self) -> None:
        """既有 loose 判定的句子不受影响。"""
        for text in ("你还记得我叫什么吗", "我今天好累"):
            with self.subTest(text=text):
                self.assertEqual(intent_of(text), "loose", text)


class PipelineIntentTest(unittest.TestCase):
    """管道层：句子里带操作词时，记忆要真的被检索并注入。"""

    def setUp(self) -> None:
        self.db = open_store(":memory:")
        self.addCleanup(self.db.close)
        self.cache = Cache(self.db.artifacts)
        self.graph = Graph(self.db.artifacts)
        self.session = "bot:FriendMessage:u1"
        self.conf = {"bm25_enabled": False, "owner_umo": self.session,
                     "explore_rate": 0.0}

    def save(self, text: str, level: str = "fact") -> object:
        number = self.cache.size()
        source = Source(f"s{number}", f"turn{number}", self.session, "u1", "user",
                        "synthetic fixture", "2026-11-28T12:00:00")
        self.db.sources.append_sources([source])
        art = make("memory", {"text": text, "level": level, "owner_umo": self.session},
                   scope="private", subject_id="u1",
                   lineage=Lineage(sources=(source.id,)))
        self.db.artifacts.commit(art, expected_revision=0, op="create",
                                 source_ids=(source.id,))
        self.cache.put(art)
        return art

    def recall(self, query: str):
        return build_block(
            self.cache, self.graph, self.db.artifacts, self.db.sources, self.session,
            query, True, self.conf.get, self.session, "u1", dry_run=True,
        )

    def test_task_framed_question_injects_the_memory(self) -> None:
        """「帮我算一下这个月生活费花了多少」必须召回生活费那条记忆。"""
        target = self.save("他这个月生活费花了八百块")
        block, info = self.recall("帮我算一下这个月生活费花了多少")
        self.assertNotEqual(info["mode"], "none")
        self.assertGreater(info["candidates"], 0)
        self.assertIn(target.header.id, info["picked_ids"])
        self.assertTrue(block)

    def test_clock_prefixed_question_is_not_short_circuited(self) -> None:
        """以「几点」开头的复合句不再被整条跳过；是否注入由证据闸门决定。"""
        self.save("他每天中午要吃一片降压药")
        _block, info = self.recall("几点了，我该吃药了吗")
        self.assertNotEqual(info["mode"], "none")


if __name__ == "__main__":
    unittest.main()
