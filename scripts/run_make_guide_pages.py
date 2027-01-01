"""MARの使い方（解説ページ）を data/guide/*.md から作り直すスクリプト

本文を直したら: python scripts/run_make_guide_pages.py
（public_html/guide/ を作り直す。ConoHa へのアップロードは別途）
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.logic.html_generator import guide_page_generator  # noqa: E402

if __name__ == "__main__":
    n = guide_page_generator.make_guide_pages()
    print(f"解説ページを {n} 本作りました: public_html/guide/")
