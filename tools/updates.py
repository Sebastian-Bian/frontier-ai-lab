"""手动检查三个官方索引中的新网址。只在本机生成阅读清单。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
import json
from pathlib import Path
import re
import ssl
import sys
from tempfile import NamedTemporaryFile
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from xml.etree import ElementTree as ET

SOURCES = {
    "OpenAI RSS": "https://openai.com/news/rss.xml",
    "OpenAI 系统卡": "https://deploymentsafety.openai.com/sitemap.xml",
    "Anthropic": "https://www.anthropic.com/sitemap.xml",
}
SLUG = r"[A-Za-z0-9][A-Za-z0-9_-]*"
# 只接受指定 HTTPS 域名和简单路径。拒绝查询串、凭据、编码字符与 Markdown 符号。
ALLOWED = {
    "OpenAI RSS": rf"https://openai\.com/index/{SLUG}(?:/{SLUG})*/?",
    "OpenAI 系统卡": rf"https://deploymentsafety\.openai\.com/{SLUG}/?",
    "Anthropic": (rf"https://www\.anthropic\.com/"
                  rf"(?:(?:news/)?claude-{SLUG}|(?:research|engineering)/{SLUG})/?"),
}
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "notes"
LIMIT = 6 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # urllib 将重定向报告为 HTTPError，避免访问索引外地址。


def download(source):
    context = ssl.create_default_context()
    # 部分 macOS Python 安装没有自带根证书。使用系统证书，始终验证主机与证书。
    if sys.platform == "darwin" and not context.get_ca_certs():
        context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    client = build_opener(NoRedirect(), HTTPSHandler(context=context))
    request = Request(SOURCES[source], headers={"User-Agent": "frontier-ai-lab/1.0"})
    with client.open(request, timeout=15) as response:
        return response.read(LIMIT + 1)


def extract(source, document):
    """保留索引顺序，去重并去掉末尾斜线。只读链接，不把正文或标题写入 Markdown。"""
    if len(document) > LIMIT:
        raise ValueError("索引超过大小限制")
    xml = document.decode("utf-8-sig")
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml or "\x00" in xml:
        raise ValueError("索引含不支持的 XML 声明或字符")
    root = ET.fromstring(xml)
    path = "{*}channel/{*}item/{*}link" if source == "OpenAI RSS" else "{*}url/{*}loc"
    urls = {}
    for item in root.findall(path):
        url = (item.text or "").strip()
        if re.fullmatch(ALLOWED[source], url):
            urls[url.rstrip("/")] = None
    if not urls:
        raise ValueError("无符合筛选规则的链接，请核对索引结构")
    return list(urls)


def samples(source, urls):
    """每个来源首次成功时只列少量阅读起点，不推断发布时间。"""
    if source == "Anthropic":
        result = []
        for section in (r"/claude-.*\d", r"/research/", r"/engineering/"):
            match = next((u for u in urls if re.search(section, u)), None)
            if match and match not in result:
                result.append(match)
        return result or urls[:2]
    if source == "OpenAI 系统卡":
        preferred = [url for url in urls if url.endswith("/gpt-oss")]
        return list(dict.fromkeys(preferred + urls))[:2]
    return urls[:2]


def load_seen(path):
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(
        not isinstance(urls, list) or not all(isinstance(u, str) for u in urls)
        for urls in data.values()
    ):
        raise ValueError("本地索引格式异常，请先备份并检查")
    return data


def save_seen(path, data):
    """临时文件写好后再替换，写入失败时不截断旧记录。"""
    f = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def check(folder, fetch=download):
    """各源独立建基线。退出码 0 全部成功，1 部分成功，2 全部失败。"""
    state = folder / "seen-urls.json"
    seen = load_seen(state)
    changes = []
    failures = []
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        jobs = {name: pool.submit(fetch, name) for name in SOURCES}
        for name, job in jobs.items():
            try:
                urls = extract(name, job.result())
            except (OSError, HTTPException, ValueError, ET.ParseError) as error:
                failures.append(name)
                print(f"{name} 读取失败，保留此前记录。{error}", file=sys.stderr)
                continue
            if name == "Anthropic" and not any("/engineering/" in u for u in urls):
                print("工程分栏未匹配到独立文章。可另查 https://www.anthropic.com/engineering")
            old = set(seen.get(name, ()))
            first = name not in seen
            added = [u for u in urls if u not in old]
            seen[name] = sorted(old.union(urls))
            label = "首次阅读示例" if first else f"新发现 {len(added)} 条"
            print(f"{name}　匹配 {len(urls)} 条，{label}")
            if first or added:
                changes.append((name, label, samples(name, urls) if first else added))

    print("索引中的发现时间不代表发布时间。未发现新网址也不能断定没有更新。")
    if changes:
        now = datetime.now(timezone.utc)
        folder.mkdir(parents=True, exist_ok=True)
        report = folder / f"reading-{now:%Y%m%dT%H%M%S%fZ}.md"
        with report.open("x", encoding="utf-8") as f:
            f.write(f"# 待读清单　{now:%Y-%m-%d %H:%M UTC}\n\n")
            f.write("日期是本次检查时间。请打开原文核对发布日期、评测条件和未披露信息。\n")
            if failures:
                f.write("\n本次未能读取 " + "、".join(failures) + "。\n")
            for name, label, links in changes:
                f.write(f"\n## {name}　{label}\n\n")
                for url in links:
                    print("  " + url)
                    f.write(f"- [ ] <{url}>\n")
        # 清单写完才记为已发现。若中途出错，宁可下次重复显示。
        save_seen(state, seen)
        print(f"阅读清单已保存到 {report}")
    return 2 if len(failures) == len(SOURCES) else int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes-dir", type=Path, default=DEFAULT_DIR,
                        help="基线与清单目录，默认在仓库的 notes/ 下")
    args = parser.parse_args()
    try:
        return check(args.notes_dir)
    except (OSError, ValueError) as error:
        print(f"本地文件读写失败，请检查目录权限与基线文件。{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
