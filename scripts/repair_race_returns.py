"""壊れた配当結果（race_returns）を db.netkeiba.com から取り直して修復する

背景:
  旧 save_race_returns_dataset は race_id を含めずに重複判定していたため、
  別レースと値（式別・馬番・配当・人気）がたまたま同じ行を消していた
  （例: 「複勝 6 170円 1人気」が年内の別レースにもあると後のレースから消える）。
  バグ修正（2026-06 頃）より前に作られた 2021・2022年の全レースと 2026年2〜6月は、
  個別ファイル（{place}/{year}/{race_id}.csv）・年まとめCSV の両方で
  単勝・複勝・枠連などの行が欠けている。

やること:
  1. 対象年（と月）の全レースを race_result から列挙し、
     さらに対象年のうち複勝・単勝の行数が足りないレースも加える
  2. 1レースずつ取り直し、検査（単勝がある / 複勝が着順から見て必要な数ある /
     行数が今のファイル以上）に通ったものだけ個別ファイルを上書きする
  3. 最後に年まとめCSV（{year}_race_returns.csv）を個別ファイルから作り直す

途中で止めても、取り直し済みのレースは logs/repair_race_returns_done.txt に記録しており、
もう一度実行すると続きから再開する。

実行例:
    python scripts/repair_race_returns.py 2021 2022 2026:2-6
    python scripts/repair_race_returns.py 2025:short      （欠けているレースだけ取り直す）
    python scripts/repair_race_returns.py 2026 --check     （取り直さずに欠けの件数だけ表示）
    python scripts/repair_race_returns.py --refresh-ai-performance
                                    （取り直し済みレースの AI 成績 ai_performance.csv を再計算）
"""

import argparse
import glob
import os
import sys
import time
import warnings

warnings.simplefilter("ignore")

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config.constants import BETTING_TYPE_LIST  # noqa: E402
from src.datasets.race_info import transform as race_info_transform  # noqa: E402
from src.logic.scraping import common  # noqa: E402
from src.managers import race_info_dataset_manager as rim  # noqa: E402

DONE_PATH = os.path.join(PROJECT_ROOT, "logs", "repair_race_returns_done.txt")
WAIT_SEC = 0.5  # サーバー負荷対策の待ち時間（1レースごと）


def _parse_spec(spec):
    """'2026:2-6' -> (2026, {2,3,4,5,6}) / '2021' -> (2021, None) / '2025:short' -> (2025, set())"""
    if ":" not in spec:
        return int(spec), None
    y, m = spec.split(":")
    if m == "short":  # 欠けているレースだけ
        return int(y), set()
    a, b = (m.split("-") + [m])[:2]
    return int(y), set(range(int(a), int(b) + 1))


def _race_table(year):
    """race_result から race_id ごとの 開催月・place_id・複勝の必要数 を作る"""
    frames = []
    for p in glob.glob(os.path.join(PROJECT_ROOT, "data", "race_result", "*", f"{year}_race_results.csv")):
        d = pd.read_csv(p, index_col=0, dtype=str, low_memory=False)
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    res = pd.concat(frames)
    res.index = res.index.astype(str)
    res["_r"] = pd.to_numeric(res["着順"], errors="coerce")
    g = res.groupby(level=0)
    t = pd.DataFrame({
        "month": g["date"].first().str.extract(r"年(\d+)月")[0].astype(float),
        "starters": g["_r"].apply(lambda s: int(s.notna().sum())),
    })
    # 複勝の払戻対象: 8頭以上は3着まで、5〜7頭は2着まで、4頭以下は発売なし（同着は増えるので下限として使う）
    t["fuku_need"] = t["starters"].map(lambda n: 3 if n >= 8 else (2 if n >= 5 else 0))
    t["place_id"] = [int(r[4:6]) for r in t.index]
    return t


def _current(race_id):
    return rim.get_race_return_csv_for_race(race_id)


def _is_short(df, fuku_need):
    if df.empty:
        return True
    return (df["式別"] == "単勝").sum() < 1 or (df["式別"] == "複勝").sum() < fuku_need


def _scrape(race_id):
    tables = common.scrape_df("https://db.netkeiba.com/race/" + str(race_id))
    df = race_info_transform.extract_race_return_table(tables)
    df = race_info_transform.format_race_return_dataframe(df)
    if df.empty:
        return pd.DataFrame()
    parts = [race_info_transform.format_type_returns_dataframe(df, b)
             for b in BETTING_TYPE_LIST if race_info_transform.type_check(df, b)]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out.index = [str(race_id)] * len(out)
    return out


def _load_done():
    if not os.path.isfile(DONE_PATH):
        return set()
    with open(DONE_PATH, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def refresh_ai_performance(race_ids):
    """取り直したレースのうち ai_performance.csv にあるものの的中・回収を計算し直す

    ai_performance.csv は未集計のレースを追記するだけで、一度入った行は再計算しないため、
    配当を直しても古い（欠けた配当で計算した）結果のまま残る。レース条件の列はそのまま、
    3モデル分の的中・回収列だけを上書きする。
    """
    from src.logic.calculators import ai_performance_calculator as calc
    from src.managers import ai_performance_dataset_manager as apm

    df = apm.get_ai_performance_dataset()
    if df.empty:
        print("ai_performance.csv が空です")
        return
    df.index = df.index.astype(str)
    ids = [r for r in df.index if r in set(race_ids)]
    changed = 0
    for rid in ids:
        race_day = pd.to_datetime(df.at[rid, "race_day"]).date()  # CSV では文字列
        res = calc.calc_race_hit_returns_all_models(race_day, rid)
        if res["mar"] is None:
            continue
        cols = {}
        for key, prefix in [("mar", ""), ("hit", "hit_"), ("val", "val_")]:
            cols.update(apm._model_result_cols(res[key], prefix))
        before = [str(df.at[rid, c]) for c in cols]
        for c, v in cols.items():
            df.at[rid, c] = v
        if before != [str(v) for v in cols.values()]:
            changed += 1
    apm.save_ai_performance_dataset(df)
    print(f"ai_performance.csv: 対象 {len(ids)}R を再計算（値が変わった {changed}R）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*", help="年 または 年:月-月（例 2021 2026:2-6）")
    ap.add_argument("--check", action="store_true", help="取り直さず、欠けているレース数だけ表示する")
    ap.add_argument("--refresh-ai-performance", action="store_true",
                    help="取り直し済みのレースについて ai_performance.csv を再計算する（specs なしでも可）")
    args = ap.parse_args()

    done = _load_done()
    if not args.specs:
        if args.refresh_ai_performance:
            refresh_ai_performance(done)
        return

    targets = []  # (race_id, place_id, year, fuku_need)
    for spec in args.specs:
        year, months = _parse_spec(spec)
        t = _race_table(year)
        if t.empty:
            print(f"{year}: race_result がありません")
            continue
        short = [rid for rid, r in t.iterrows() if _is_short(_current(rid), r.fuku_need)]
        in_month = t.index[t["month"].isin(months)].tolist() if months is not None else t.index.tolist()
        pick = sorted(set(in_month) | set(short)) if not args.check else short
        print(f"{year}: 全{len(t)}R / 単勝・複勝が欠けている {len(short)}R / 取り直し対象 {len(pick)}R")
        targets += [(rid, int(t.at[rid, "place_id"]), year, int(t.at[rid, "fuku_need"])) for rid in pick]
    if args.check:
        return

    todo = [x for x in targets if x[0] not in done]
    print(f"取り直し {len(todo)}R（済み {len(targets) - len(todo)}R はスキップ）")
    os.makedirs(os.path.dirname(DONE_PATH), exist_ok=True)

    fixed = same = failed = 0
    failed_ids = []
    start = time.time()
    with open(DONE_PATH, "a", encoding="utf-8") as log:
        for i, (rid, pid, year, need) in enumerate(todo, 1):
            try:
                new = _scrape(rid)
            except Exception as e:  # noqa: BLE001
                print(f"  取得エラー {rid}: {e}")
                new = pd.DataFrame()
            old = _current(rid)
            ok = (not new.empty and not _is_short(new, need) and len(new) >= len(old))
            if ok:
                if len(new) > len(old):
                    fixed += 1
                else:
                    same += 1
                rim.save_race_return_for_race_id(rid, new)
                log.write(rid + "\n"); log.flush()
            else:
                failed += 1
                failed_ids.append(rid)
            if i % 200 == 0 or i == len(todo):
                el = time.time() - start
                print(f"  {i}/{len(todo)}  修復 {fixed} / 変化なし {same} / 失敗 {failed}  "
                      f"（経過 {el / 60:.0f}分、残り約 {el / i * (len(todo) - i) / 60:.0f}分）", flush=True)
            time.sleep(WAIT_SEC)

    # 年まとめCSVを個別ファイルから作り直す
    for year, pid in sorted({(y, p) for _, p, y, _ in targets}):
        rim.consolidate_race_returns(pid, year)
    print(f"年まとめCSVを作り直しました: {sorted({y for _, _, y, _ in targets})}")
    print(f"結果: 修復 {fixed}R / 変化なし {same}R / 失敗 {failed}R")
    if failed_ids:
        print("失敗（今のファイルのまま）:", " ".join(failed_ids[:50]), "..." if len(failed_ids) > 50 else "")
    if args.refresh_ai_performance:
        refresh_ai_performance(_load_done())


if __name__ == "__main__":
    main()
