"""robots.txt・sitemap.xml・ads.txt（Forge: HTMLFactory）の生成

検索エンジンへのインデックス登録・広告配信のために必要なファイルを生成する。
sitemap.xmlは、ページ生成ロジックを個別に再現するのではなく、
public_html配下に実際に生成済みの.htmlファイルを列挙することで作る
（生成ロジックと内容がズレる心配がなく、確実に実態と一致する）。
noindex のページ（出馬表の大半・404 など）は載せない。検索に出さないページを
sitemap で送ると、Google から見て「自動生成ページばかりのサイト」に見えるため。
毎日の update_today_content（scripts/run_update_today_content.py）で作り直す。
"""

import os
import re
from datetime import datetime

from src.config import paths
from src.logic.html_generator.site_nav_html import SITE_URL

# AdSense のサイト運営者ID（全ページの広告コードの ca-pub-XXXX と同じ）
ADSENSE_PUBLISHER_ID = "pub-5124016618612171"

_NOINDEX_PATTERN = re.compile(r'<meta\s+name="robots"\s+content="[^"]*noindex', re.IGNORECASE)


def robots_txt_content():
    """robots.txtの内容を返す（全クローラーに全ページの取得を許可し、sitemapを案内する）"""
    return f"""User-agent: *
Allow: /

Sitemap: {SITE_URL}/sitemap.xml
"""


def ads_txt_content():
    """ads.txtの内容を返す（AdSense が設置を推奨する、広告販売者の宣言ファイル）"""
    return f"google.com, {ADSENSE_PUBLISHER_ID}, DIRECT, f08c47fec0942fa0\n"


def _is_noindex(path):
    """HTMLの<head>に noindex の robots メタタグがあれば True"""
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            head = f.read(8192)
    except OSError:
        return True
    return bool(_NOINDEX_PATTERN.search(head))


def _list_html_pages():
    """public_html配下の検索に載せる.htmlを、(URL, 最終更新日) の一覧で返す（URL昇順）

    index.htmlは、ディレクトリ自体（末尾"/"）のURLにする
    （https://mar-keiba.com/ と https://mar-keiba.com/index.html の重複URLを
    sitemap上で増やさないため、site_nav_html._home_hrefと同じ方針）。
    最終更新日はファイルの更新日時（全ページを「今日」にすると、Google が lastmod を信用しなくなる）。
    """
    pages = {}
    for root, _dirs, files in os.walk(paths.PUBLIC_HTML_PATH):
        for filename in sorted(files):
            if not filename.endswith(".html"):
                continue
            path = os.path.join(root, filename)
            if _is_noindex(path):
                continue
            rel_dir = os.path.relpath(root, paths.PUBLIC_HTML_PATH).replace("\\", "/")
            rel_dir = "" if rel_dir == "." else f"{rel_dir}/"
            name = "" if filename == "index.html" else filename
            url = f"{SITE_URL}/{rel_dir}{name}"
            pages[url] = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d")
    return sorted(pages.items())


def _list_html_urls():
    """検索に載せるページのURL一覧（昇順）"""
    return [url for url, _ in _list_html_pages()]


def sitemap_xml_content():
    """sitemap.xmlの内容を返す"""
    url_entries = "\n".join(
        f"  <url>\n    <loc>{url}</loc>\n    <lastmod>{lastmod}</lastmod>\n  </url>"
        for url, lastmod in _list_html_pages()
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{url_entries}\n"
        "</urlset>\n"
    )


def make_robots_txt():
    """public_html/robots.txt を生成する"""
    os.makedirs(paths.PUBLIC_HTML_PATH, exist_ok=True)
    with open(os.path.join(paths.PUBLIC_HTML_PATH, "robots.txt"), "w", encoding="utf-8") as f:
        f.write(robots_txt_content())


def make_ads_txt():
    """public_html/ads.txt を生成する"""
    os.makedirs(paths.PUBLIC_HTML_PATH, exist_ok=True)
    with open(os.path.join(paths.PUBLIC_HTML_PATH, "ads.txt"), "w", encoding="utf-8") as f:
        f.write(ads_txt_content())


def make_sitemap_xml():
    """public_html/sitemap.xml を生成する

    全ページを開いて noindex を確かめるため、初回は1分以上かかることがある。
    内容を作り終えてから書き込む（途中で止めても、前回の sitemap.xml が空にならない）。
    """
    os.makedirs(paths.PUBLIC_HTML_PATH, exist_ok=True)
    content = sitemap_xml_content()
    path = os.path.join(paths.PUBLIC_HTML_PATH, "sitemap.xml")
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_path, path)
