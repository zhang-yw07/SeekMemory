"""D11 回归：随机性只该用在“证据接近”的地方，寒暄不该凭空浮现记忆。

旧行为（本文件锁定其反面）：
- `explore_rate` 从落选池随机抽一条，直接顶掉 top-k 的最后一名——哪怕落选项证据差很多；
- `drift` 不看意图，纯寒暄「嗯 / 晚安 / 哈哈」也会注入一条无关记忆。

新契约：
1. 只有落选池最好的一条与已选末位证据差距 < 15% 时才允许 explore；
2. `mode=none`（整句寒暄 / 纯时间问题）不触发 drift，其余路径保持既有偶然浮现。
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.artifact import Lineage, Strength, make  # noqa: E402
from core.graph import Graph  # noqa: E402
from core.source import Source  # noqa: E402
from recall.pipeline import build_block  # noqa: E402
from recall.score import select  # noqa: E402
from store import open_store  # noqa: E402
from store.cache import Cache  # noqa: E402


def _memory(text: str, *, weight: float = 1.0, arousal: float = 0.0) -> object:
    return make("memory", {"text": text, "level": "fact"},
                strength=Strength(weight=weight, arousal=arousal))


class ExploreTailGapTest(unittest.TestCase):
    """explore 只在尾部证据接近时替换，不能丢掉明确的正确答案。"""

    def test_explore_does_not_drop_a_clear_winner(self) -> None:
        """落选项证据明显更差时，explore=1.0 也不能替换已选中的记忆。"""
        memories = [
            _memory("他每天要吃降压药"),
            _memory("他每天要吃维生素"),
            _memory("他每天要喝牛奶"),
        ]
        query = "我每天要吃什么药"
        base = [art.header.id for art in select(memories, query, 0.0, k=2, explore=0.0)]
        explored = [art.header.id for art in select(memories, query, 0.0, k=2, explore=1.0)]
        self.assertEqual(base, explored)
        self.assertIn("维生素", "".join(
            art.payload["text"] for art in select(memories, query, 0.0, k=2, explore=1.0)))

    def test_explore_still_replaces_on_a_near_tie(self) -> None:
        """两条证据几乎相同的记忆之间仍允许探索，避免把随机性整体关死。"""
        memories = [
            _memory("他每天要吃维生素C"),
            _memory("他每天要吃维生素B"),
        ]
        query = "我每天要吃什么维生素"
        base = [art.header.id for art in select(memories, query, 0.0, k=1, explore=0.0)]
        explored = [art.header.id for art in select(memories, query, 0.0, k=1, explore=1.0)]
        self.assertEqual(len(base), 1)
        self.assertEqual(len(explored), 1)
        self.assertNotEqual(base, explored)


class DriftIntentTest(unittest.TestCase):
    """寒暄不触发偶然浮现；其他路径的 drift 保持可用。"""

    def setUp(self) -> None:
        self.db = open_store(":memory:")
        self.addCleanup(self.db.close)
        self.cache = Cache(self.db.artifacts)
        self.graph = Graph(self.db.artifacts)
        self.session = "bot:FriendMessage:u1"
        self.conf = {"bm25_enabled": False, "owner_umo": self.session,
                     "explore_rate": 0.0, "source_recall_enabled": False}
        self.save("他养了一只猫叫团子")

    def save(self, text: str) -> None:
        number = self.cache.size()
        source = Source(f"s{number}", f"turn{number}", self.session, "u1", "user",
                        "synthetic fixture", "2026-11-28T12:00:00")
        self.db.sources.append_sources([source])
        art = make("memory", {"text": text, "level": "scene", "owner_umo": self.session},
                   scope="private", subject_id="u1",
                   lineage=Lineage(sources=(source.id,)))
        self.db.artifacts.commit(art, expected_revision=0, op="create",
                                 source_ids=(source.id,))
        self.cache.put(art)

    def recall(self, query: str):
        return build_block(
            self.cache, self.graph, self.db.artifacts, self.db.sources, self.session,
            query, True, self.conf.get, self.session, "u1", dry_run=True,
        )

    def test_greeting_injects_nothing(self) -> None:
        """「嗯 / 晚安 / 哈哈 / 在吗」不应注入任何记忆。"""
        for text in ("嗯", "晚安", "哈哈", "在吗"):
            with self.subTest(text=text):
                block, info = self.recall(text)
                self.assertEqual(info["mode"], "none")
                self.assertEqual(block, "")

    def test_mode_none_blocks_drift_even_when_it_would_fire(self) -> None:
        """把 drift 概率强行拉满，mode=none 仍必须拦住它。"""
        with patch("recall.pipeline.should_drift", return_value=True):
            block, info = self.recall("嗯")
        self.assertEqual(info["mode"], "none")
        self.assertEqual(block, "")

    def test_non_none_query_keeps_drift_path(self) -> None:
        """非 none 的查询仍走偶然浮现——不能把 drift 整体关死。"""
        with patch("recall.pipeline.should_drift", return_value=True):
            block, info = self.recall("今天下午三点开会")
        self.assertNotEqual(info["mode"], "none")
        self.assertTrue(block)


if __name__ == "__main__":
    unittest.main()
