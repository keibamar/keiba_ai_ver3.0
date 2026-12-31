"""週末レース振り返り記事（②）を生成するバッチ（bat/MakeHTML/make_weekly_review.bat から呼ばれる）

毎週火曜 21:00 実行想定。直近の土曜から実行日までの開催日（土・日、月曜祝日、
年始の火曜開催など）をすべて対象とする。

記事テキストは Claude API（claude-api-client）で生成し、
public_html/trend/review_YYYYMMDD.html として出力する。

依存: ANTHROPIC_API_KEY 環境変数（.env ファイルに設定）
"""

import os
import sys
import warnings
from datetime import date, timedelta

warnings.simplefilter("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# .env ファイルから環境変数を読み込む
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
except ImportError:
    pass  # python-dotenv が無くても env 変数が直接設定されていれば動く

from src.logic.article_generator import weekly_review_article  # noqa: E402
from src.logic.html_generator import weekly_review_generator  # noqa: E402


def _get_race_days(today: date) -> list[date]:
    """直近の土曜から実行日（当日を含む）までで、レース一覧がある開催日を日付順に返す

    普段は [土, 日]（月曜祝日があれば [土, 日, 月]）。年始の月・火開催なら [月, 火]。
    """
    from src.managers import race_card_dataset_manager
    saturday = today - timedelta(days=(today.weekday() - 5) % 7)
    days = [saturday + timedelta(days=i) for i in range((today - saturday).days + 1)]
    return [d for d in days if not race_card_dataset_manager.get_race_time_id_list_df(d).empty]


_GRADE_ORDER = {"G1": 0, "G2": 1, "G3": 2}


def _select_main_race(graded_races: list[dict]) -> str:
    """タイトル用のメインレース名を返す

    その週でいちばんグレードの高いレースを選ぶ。同じグレードが複数あるときは
    開催順（日付→レース順）に「・」でつないで全部入れる（例: 有馬記念・ホープフルS）。
    重賞が無い週は空文字。
    """
    if not graded_races:
        return ""
    top = min(_GRADE_ORDER.get(r.get("grade"), 99) for r in graded_races)
    names = [r["race_name"] for r in graded_races
             if _GRADE_ORDER.get(r.get("grade"), 99) == top]
    return "・".join(dict.fromkeys(names))


if __name__ == "__main__":
    today = date.today()
    race_days = _get_race_days(today)
    if not race_days:
        print("直近の土曜から今日までに開催が無いため、振り返り記事の生成をスキップしました。")
        sys.exit(0)
    sat, sun = race_days[0], (race_days[-1] if len(race_days) > 1 else None)

    print("対象: " + " / ".join(str(d) for d in race_days))

    article_text, data = weekly_review_article.generate(sat, sun, race_days=race_days)

    if not article_text:
        print("記事テキストが生成できませんでした。終了します。")
        sys.exit(1)

    # 開催場・メインレース・pub_date を自動検出
    main_race = _select_main_race(data.get("graded_races", []))

    _PLACE = {
        "01": "札幌", "02": "函館", "03": "福島", "04": "新潟",
        "05": "東京", "06": "中山", "07": "中京", "08": "京都",
        "09": "阪神", "10": "小倉",
    }
    seen: set[str] = set()
    venues: list[str] = []
    for s in data.get("race_summaries", []):
        pc = str(s["race_id"])[4:6]
        v = _PLACE.get(pc, pc)
        if v not in seen:
            seen.add(v)
            venues.append(v)

    pub_date = today  # 振り返りは実行日（火曜）を公開日とする

    weekly_review_generator.make_weekly_review_page(
        sat, sun, article_text, data,
        article_type="振り返り",
        main_race=main_race,
        pub_date=pub_date,
        venues=venues,
        race_days=race_days,
    )
    print("週末振り返り記事の生成が完了しました。")
