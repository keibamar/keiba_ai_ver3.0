"""MARの使い方（解説ページ）の HTML 生成

本文は data/guide/*.md に Markdown で書く（運営者が自分の言葉で直しやすいように、
HTML ではなく Markdown を正とする）。1ファイル = 1ページで、先頭に次のヘッダーを書く:

    title: MAR指数と推奨度の見方
    description: 検索結果に出る説明文（120字程度）
    order: 2
    ---
    （ここから本文。見出し・箇条書き・表・太字・[リンク](../performance/index.html) が使える）

出力: public_html/guide/<ファイル名>.html と public_html/guide/index.html（一覧）。
実行: python scripts/run_make_guide_pages.py
"""

import glob
import os
import re
from datetime import datetime

from src.config import paths
from src.logic.html_generator.site_nav_html import (
    AD_SLOT_IN_CONTENT_1,
    SITE_NAME,
    SITE_URL,
    ad_unit_html,
    adsense_script_html,
    breadcrumb_html,
    ga4_script_html,
    meta_tags_html,
    site_footer_html,
    site_nav_html,
)
from src.logic.html_generator.trend_page_generator import _css_version, _text_to_html, _write_html

GUIDE_SRC_DIR = os.path.join(paths.DATA_PATH, "guide")
GUIDE_DIR = os.path.join(paths.PUBLIC_HTML_PATH, "guide")
GUIDE_LABEL = "MARの使い方"

_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")


def parse_guide_source(text):
    """Markdown ソースを (meta dict, 本文) に分ける"""
    meta = {}
    header, sep, body = text.partition("\n---\n")
    if not sep:
        return meta, text
    for line in header.splitlines():
        key, colon, value = line.partition(":")
        if colon:
            meta[key.strip()] = value.strip()
    return meta, body


def markdown_to_html(body):
    """本文の Markdown を HTML にする（コラムと同じ変換 + リンク）"""
    return _LINK_PATTERN.sub(r'<a href="\2">\1</a>', _text_to_html(body))


def load_guides():
    """data/guide/*.md を読み、order 順の一覧 [{slug, title, description, order, body, updated}] を返す"""
    guides = []
    for path in glob.glob(os.path.join(GUIDE_SRC_DIR, "*.md")):
        with open(path, encoding="utf-8") as f:
            meta, body = parse_guide_source(f.read().replace("\r\n", "\n"))
        guides.append({
            "slug": os.path.splitext(os.path.basename(path))[0],
            "title": meta.get("title", ""),
            "description": meta.get("description", ""),
            "order": int(meta.get("order", 99)),
            "body": body,
            "updated": datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y年%m月%d日"),
        })
    return sorted(guides, key=lambda g: (g["order"], g["slug"]))


def _page_html(title, description, url, breadcrumb_items, current_path, main_html):
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  {adsense_script_html()}
  {ga4_script_html()}
  {meta_tags_html(title, description, url, og_type="article")}
  <link rel="stylesheet" href="../assets/css/styles.css?v={_css_version()}">
  <link rel="canonical" href="{url}">
</head>
<body>
{site_nav_html(base_path="../", current_path=current_path, breadcrumb_items=breadcrumb_items)}
<main>
  {breadcrumb_html(breadcrumb_items, base_path="../")}
{main_html}
</main>
{site_footer_html("../")}
</body>
</html>"""


def _other_guides_html(guides, current_slug):
    items = "".join(
        f'<li><a href="{g["slug"]}.html">{g["title"]}</a></li>'
        for g in guides if g["slug"] != current_slug
    )
    return f'<section class="guide-related"><h3 class="trend-section-title">ほかの解説</h3><ul class="trend-md-list">{items}</ul></section>' if items else ""


def guide_page_html(guide, guides):
    """解説ページ1枚の HTML を返す"""
    url = f"{SITE_URL}/guide/{guide['slug']}.html"
    breadcrumb_items = [(GUIDE_LABEL, "guide/index.html"), (guide["title"], None)]
    main_html = f"""  <article class="trend-article guide-article">
    <header class="trend-header">
      <div class="trend-date-badge review-badge">{GUIDE_LABEL}</div>
      <h1 class="trend-title">{guide["title"]}</h1>
      <p class="trend-generated-at">更新日: {guide["updated"]}</p>
    </header>
    <div class="trend-text-body">
      {markdown_to_html(guide["body"])}
    </div>
    {ad_unit_html(AD_SLOT_IN_CONTENT_1)}
    {_other_guides_html(guides, guide["slug"])}
    <p class="diary-back-link"><a href="index.html">← {GUIDE_LABEL}の一覧へ戻る</a></p>
  </article>"""
    return _page_html(f"{guide['title']}｜{SITE_NAME}", guide["description"], url,
                      breadcrumb_items, "guide/index.html", main_html)


def guide_index_html(guides):
    """解説ページ一覧（guide/index.html）の HTML を返す"""
    items = "\n".join(
        f'      <li class="trend-index-entry"><a href="{g["slug"]}.html"><strong>{g["title"]}</strong></a>'
        f'<br><span>{g["description"]}</span></li>'
        for g in guides
    )
    main_html = f"""  <article class="trend-article guide-article">
    <header class="trend-header">
      <h1 class="trend-title">{GUIDE_LABEL}</h1>
      <p class="trend-subtitle">MARの予想の仕組みと、出馬表・指数・成績の見方を解説します。</p>
    </header>
    <ul class="trend-index-list guide-index-list">
{items}
    </ul>
  </article>"""
    return _page_html(
        f"{GUIDE_LABEL}｜{SITE_NAME}",
        "競馬予想AI「MAR」の仕組み、MAR指数・推奨度の見方、3つのモデルの違い、障害戦の見方、回収率の考え方を解説します。",
        f"{SITE_URL}/guide/", [(GUIDE_LABEL, None)], "guide/index.html", main_html)


def make_guide_pages():
    """data/guide/*.md から public_html/guide/ の全ページを作り直す。作ったページ数を返す"""
    guides = load_guides()
    os.makedirs(GUIDE_DIR, exist_ok=True)
    for guide in guides:
        _write_html(os.path.join(GUIDE_DIR, f"{guide['slug']}.html"), guide_page_html(guide, guides))
    _write_html(os.path.join(GUIDE_DIR, "index.html"), guide_index_html(guides))
    return len(guides)
