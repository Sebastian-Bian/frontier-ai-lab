"""Build a single-file reader from the trusted sources of this course."""
import html
import json
import posixpath
import re
from pathlib import Path
from urllib.parse import unquote

from latex2mathml.converter import convert
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parents[1]
TITLES = [
    "起点与第一次更新", "AI 的发展脉络", "从概率到梯度", "网络与自动微分",
    "手算 Transformer", "预训练与泛化", "算力与系统", "偏好与对齐",
    "推理与验证", "检索与智能体", "多模态学习", "评估与机制干预", "前沿发布拆解",
]
CHAPTERS = {"README.md": ("导读", "学习路线")}
for n, name in enumerate(TITLES):
    lesson, = (ROOT / "lessons").glob(f"{n:02d}-*.md")
    section = "基础" if n < 4 else "训练" if n < 9 else "研究"
    CHAPTERS[lesson.relative_to(ROOT).as_posix()] = (section, f"{n:02d}　{name}")
for path, name in [("architecture", "公开架构复算"), ("finetune", "LoRA 微调实验"),
                   ("glossary", "中英术语表"), ("reading", "论文工作台"),
                   ("projects", "结课研究项目"), ("watch", "追踪新发布"),
                   ("templates/paper", "论文笔记模板"), ("templates/experiment", "实验记录模板"),
                   ("templates/update", "更新记录模板")]:
    CHAPTERS[f"research/{path}.md"] = ("专题" if "/" not in path else "记录", name)
CHAPTERS["tools/README.md"] = ("记录", "离线版维护")


def mathml(formula, settings):
    kind = "block" if settings["display_mode"] else "inline"
    return convert(formula, display=kind).replace("<math ", f'<math title="{html.escape(formula)}" ', 1)


def render(source, path, pages):
    def link(match):
        dest = unquote(html.unescape(match.group(1)))
        if dest.startswith("https://"):
            return match.group(0) + ' target="_blank" rel="noopener noreferrer"'
        rel = posixpath.normpath(posixpath.join(posixpath.dirname(path), dest))
        if rel == "study.html":
            return 'href="#experiment"'
        if rel not in pages:
            raise ValueError(f"{path} links to missing page {rel!r}")
        return f'href="#{rel}"'

    md = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    md.use(dollarmath_plugin, renderer=mathml, allow_labels=False)
    body = md.render(source)
    body = re.sub(r'href="([^"]+)"', link, body)
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    if path in {"README.md", "lessons/00-start.md", "lessons/02-probability.md"}:
        heading = "第一个问题" if path == "README.md" else "第一次的 35 分钟" if "00-" in path else "在纸上更新两个分数"
        target = f"<h2>{heading}</h2>"
        assert target in body
        body = body.replace(target, target + '<div id="experiment"></div>')
    if path == "lessons/04-transformer.md":
        heading = "<h3>用铅笔做一次泄漏检查</h3>"
        assert heading in body
        body = body.replace(heading, heading + '<div id="attention"></div>')
    return body


def build():
    pages = {key: [section, title, ""] for key, (section, title) in CHAPTERS.items()}
    for folder in ("labs", "tests", "tools"):
        for p in sorted((ROOT / folder).glob("*.py")):
            if p.name in ("__init__.py", "build_reader.py"):
                continue
            rel = p.relative_to(ROOT).as_posix()
            pages[rel] = ["源码", rel, f"<h1>{rel}</h1><pre><code>{html.escape(p.read_text(encoding='utf8'))}</code></pre>"]
    all_md = {p.relative_to(ROOT).as_posix() for d in ("lessons", "research") for p in (ROOT/d).rglob("*.md")}
    assert all_md.issubset(pages), f"Add to reader: {all_md.difference(pages)}"
    for rel in CHAPTERS:
        pages[rel][2] = render((ROOT / rel).read_text(encoding="utf8"), rel, pages)
    data = json.dumps(pages, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = (ROOT / "tools/reader.html").read_text(encoding="utf8")
    result = template.replace("/*COURSE_DATA*/", data)
    (ROOT / "study.html").write_text(result, encoding="utf8")
    print(f"Built {len(CHAPTERS)} chapters and {len(pages)-len(CHAPTERS)} source files, {len(result.encode('utf8')):,} bytes.")


if __name__ == "__main__":
    build()
