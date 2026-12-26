"""离线 XML 固定样本。所有本地状态都写入临时目录。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from tools import updates


RSS = "OpenAI RSS"
CARDS = "OpenAI 系统卡"
ANTHROPIC = "Anthropic"
ARTICLE = "https://openai.com/index/example"
CARD = "https://deploymentsafety.openai.com/example"
ANT = "https://www.anthropic.com/"


def rss(*urls):
    items = "".join(f"<item><link>{escape(u)}</link></item>" for u in urls)
    return f"<rss><channel>{items}</channel></rss>".encode()


def sitemap(*urls):
    items = "".join(f"<url><loc>{escape(u)}</loc></url>" for u in urls)
    return f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{items}</urlset>'.encode()


class TestUpdates(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "notes"
        self.state = self.folder / "seen-urls.json"
        self.feeds = {
            RSS: rss(ARTICLE, ARTICLE + "/", ARTICLE + "-2", ARTICLE + "-3"),
            CARDS: sitemap(CARD, CARD + "/details"),
            ANTHROPIC: sitemap(ANT + "claude-demo-5", ANT + "news/claude-demo-3",
                               ANT + "research/ab", ANT + "engineering/cd", ANT + "careers"),
        }

    def run_check(self):
        def fetch(name):
            value = self.feeds[name]
            if isinstance(value, Exception):
                raise value
            return value
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return updates.check(self.folder, fetch=fetch)

    def test_baseline_then_only_new(self):
        self.assertEqual(self.run_check(), 0)
        indexed = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertEqual(len(indexed[RSS]), 3)
        self.assertEqual(indexed[CARDS], [CARD])
        self.assertEqual(len(indexed[ANTHROPIC]), 4)
        first, = self.folder.glob("reading-*.md")
        self.assertNotIn(ARTICLE + "-3", first.read_text(encoding="utf-8"))
        first.write_text("读过，个人备注", encoding="utf-8")
        self.assertEqual(self.run_check(), 0)
        self.assertEqual(len(list(self.folder.glob("*.md"))), 1)

        self.feeds[RSS] = rss(ARTICLE + "-4")
        self.assertEqual(self.run_check(), 0)
        self.assertEqual(first.read_text(encoding="utf-8"), "读过，个人备注")
        second, = [p for p in self.folder.glob("*.md") if p != first]
        self.assertIn(ARTICLE + "-4", second.read_text(encoding="utf-8"))
        self.assertNotIn(ARTICLE + "-2", second.read_text(encoding="utf-8"))
        self.feeds[RSS] = rss(ARTICLE)  # 从滚动索引暂时消失的旧文不应重复提示。
        self.assertEqual(self.run_check(), 0)
        self.assertEqual(len(list(self.folder.glob("*.md"))), 2)
        self.assertEqual(len(json.loads(self.state.read_text(encoding="utf-8"))[RSS]), 4)

    def test_partial_success_then_recovery(self):
        self.feeds[CARDS] = TimeoutError()
        self.assertEqual(self.run_check(), 1)
        self.assertNotIn(CARDS, json.loads(self.state.read_text(encoding="utf-8")))
        self.feeds[CARDS] = sitemap(CARD)
        self.feeds[RSS] = b"<rss>"
        self.feeds[ANTHROPIC] = sitemap(ANT + "research/new")
        self.assertEqual(self.run_check(), 1)
        indexed = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertIn(ARTICLE, indexed[RSS])
        self.assertEqual(indexed[CARDS], [CARD])
        self.assertIn(ANT + "research/new", indexed[ANTHROPIC])

    def test_empty_or_unreadable_indexes_keep_old_state(self):
        self.run_check()
        prior = self.state.read_bytes()
        self.feeds = {RSS: rss(), CARDS: TimeoutError(), ANTHROPIC: b"<html/>"}
        self.assertEqual(self.run_check(), 2)
        self.assertEqual(self.state.read_bytes(), prior)

    def test_corrupted_state_not_reset(self):
        self.folder.mkdir()
        self.state.write_text('{"OpenAI RSS": 5}', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_check()
        self.assertEqual(self.state.read_text(encoding="utf-8"), '{"OpenAI RSS": 5}')

    def test_unsafe_or_unrelated_links_filtered(self):
        raw = rss(ARTICLE, "https://openai.com.example.org/index/other",
                  "https://openai.com@example.org/index/other", "http://openai.com/index/other",
                  ARTICLE + "?next=other", ARTICLE + "/../other", ARTICLE + "#title",
                  ARTICLE + "\n- [ ] text", ARTICLE + "%0Atext", "https://openai.com/careers")
        self.assertEqual(updates.extract(RSS, raw), [ARTICLE])
        with self.assertRaises(ValueError):
            updates.extract(RSS, b"<!DOCTYPE rss>" + raw)
        with self.assertRaises(ValueError):
            updates.extract(RSS, b"x" * (updates.LIMIT + 1))


if __name__ == "__main__":
    unittest.main()
