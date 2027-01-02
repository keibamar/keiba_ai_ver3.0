"""予想結果のテキスト化・メール／X(Twitter)配信を担うモジュール

旧 src/RacePrediction/make_text.py（make_race_text/extract_top5_pred）、
libs/mail_api.py、libs/post_text.py からの移植。

配当結果レポート（make_return_text等）・日次配信オーケストレーションは対象外。
"""

import datetime
import os
import smtplib
import ssl
from email.mime.text import MIMEText

import tweepy
from dotenv import find_dotenv, load_dotenv

from src.config import paths
from src.config.constants import NAME_LIST
from src.config.lists import SYMBOL_LIST
from src.managers import race_card_dataset_manager

load_dotenv(find_dotenv())

# Gmail送信用（.envのGMAIL_ACCOUNT/GMAIL_APP_PASSWORD/GMAIL_SEND_TOで設定）
GMAIL_ACCOUNT = os.environ["GMAIL_ACCOUNT"]
GMAIL_APP_PASSWORD = os.environ["GMAIL_APP_PASSWORD"]
GMAIL_SEND_TO = os.environ["GMAIL_SEND_TO"]

# X(Twitter) APIキー（.envのX_API_KEY等で設定）
X_API_KEY = os.environ["X_API_KEY"]
X_API_SECRET = os.environ["X_API_SECRET"]
X_ACCESS_TOKEN = os.environ["X_ACCESS_TOKEN"]
X_ACCESS_TOKEN_SECRET = os.environ["X_ACCESS_TOKEN_SECRET"]


def make_test_error(e):
    """エラー時動作を記載する

    Args:
        e (Exception) : エラー内容
    """
    print(__name__ + ":" + __file__)
    print(f"{e.__class__.__name__}: {e}")


def extract_top5_pred(race_data_df):
    """予想結果の上位5頭のリストを返す

    rank列の値と一致する行を1つずつ探す実装だと、スコアが同値で順位が
    重複する馬がいる場合（rank=2,3,4が誰にも付かず欠番になる等）に
    5頭未満しか抽出できなくなる。スコアの降順で並べて上位5行を取る方式にし、
    順位の重複・欠番に関係なく必ず5頭（出走数が5未満ならその頭数）を返す。

    並び順はHTMLのMAR列と一致させるため idx_mar を優先し、
    idx_mar が未計算の場合は score にフォールバックする。

    Args:
        race_data_df(pd.DataFrame) : 出馬表データセット
    Returns:
        result_list(list) : 上位5頭の[馬番, 馬名]のリスト(idx_mar降順)
    """
    import pandas as pd
    if (
        "idx_mar" in race_data_df.columns
        and not pd.to_numeric(race_data_df["idx_mar"], errors="coerce").isna().all()
    ):
        sort_col = "idx_mar"
    elif "score" in race_data_df.columns:
        sort_col = "score"
    else:
        return []
    sorted_df = race_data_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    result_list = []
    for i in range(min(5, len(sorted_df))):
        result_list.append([sorted_df.at[i, "馬番"], sorted_df.at[i, "馬名"]])
    return result_list


def make_race_text(race_day, race_id):
    """レースの予想のテキスト作成

    Args:
        race_day(date) : レース開催日
        race_id(int) : race_id
    """
    # 予想結果を抽出
    race_data_df = race_card_dataset_manager.get_race_cards(race_day, race_id)
    if "rank" not in race_data_df.columns:
        print("not rank:" + str(race_id))
        return
    try:
        from src.logic.betting.ticket_advisor import compute_consensus_confidence

        # 予想結果から上位5頭を抽出
        pred_list = extract_top5_pred(race_data_df)

        # 複数モデル合意信頼度
        conf = compute_consensus_confidence(race_data_df)
        tan_lv  = conf["tan_lv"]
        fuku_lv = conf["fuku_lv"]
        n_agree = conf["n_agree"]
        n_total = conf["n_total"]

        # テキストファイルの準備
        folder_path = os.path.join(paths.RACE_PREDICTION_TEXT_PATH, race_day.strftime("%Y%m%d"))
        os.makedirs(folder_path, exist_ok=True)
        text_data_path = os.path.join(folder_path, f"{race_id}.txt")

        f = open(text_data_path, "w", encoding="UTF-8")

        # 開催情報の抽出
        place_id = int(str(race_id)[4] + str(race_id)[5])
        race_num = int(str(race_id)[10] + str(race_id)[11])
        time_id_df = race_card_dataset_manager.get_race_time_id_list_df(race_day)
        row = time_id_df[time_id_df["race_id"] == str(race_id)]
        if not row.empty:
            race_name = row.iloc[0]["race_name"]
            race_time = row.iloc[0]["race_time"]
            start_time = race_time[:2] + ":" + race_time[2:]
        else:
            race_name = ""
            start_time = ""

        # 日付の出力
        f.write(str(race_day.year) + "/" + str(race_day.month) + "/" + str(race_day.day) + "\n")
        # 開催情報の出力
        f.write(NAME_LIST[place_id - 1] + str(race_num) + "R" + " " + race_name + " " + start_time + "\n\n")
        # 予想の出力
        for rank in range(5):
            if rank < len(pred_list):
                f.write(" " + SYMBOL_LIST[rank] + " " + str(pred_list[rank][0]) + " " + pred_list[rank][1] + "\n")
        # 信頼度の出力
        tan_stars  = {"大": "★★★", "中": "★★", "小": "★"}.get(tan_lv, "")
        fuku_stars = {"大": "★★★", "中": "★★", "小": "★"}.get(fuku_lv, "")
        f.write(f"\n単勝信頼度:{tan_lv}{tan_stars}  複勝信頼度:{fuku_lv}{fuku_stars}\n")
        # タグの出力
        f.write("#MAR競馬予想\n")
        f.write("#競馬予想AI\n")
        f.write("#競馬 #競馬予想\n")
        f.write("#" + NAME_LIST[place_id - 1] + "競馬場\n")

        f.close()
    except Exception as e:
        make_test_error(e)


# txtファイルの内容を読み込む関数（改行を考慮）
def read_txt_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        print("指定されたファイルが見つかりません！")
        return ""


# txtファイルの内容を処理し、タイトルと本文を返す関数
def process_txt_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            lines = [line.strip() for line in file if line.strip()]  # 空行を削除
            if len(lines) < 2:
                print("ファイルに十分な内容がありません！")
                return "タイトルなし", "\n".join(lines)
            title = lines[0] + " " + lines[1]  # 最初の2行をタイトルに結合
            body = "\n".join(lines[2:])  # 3行目以降を本文に
            return title, body
    except FileNotFoundError:
        print("指定されたファイルが見つかりません！")
        return "エラー", "ファイルが見つかりませんでした！"


# 件名、送信先アドレス、本文を渡してメールオブジェクトを生成する関数
def make_mime_text(mail_to, subject, body):
    # MIMETextで改行を保持
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["To"] = mail_to
    msg["From"] = GMAIL_ACCOUNT
    return msg


# smtp経由でメール送信する関数
def send_gmail(msg):
    try:
        server = smtplib.SMTP_SSL(
            "smtp.gmail.com", 465,
            context=ssl.create_default_context(),
            timeout=30,
        )
        server.set_debuglevel(0)
        server.login(GMAIL_ACCOUNT, GMAIL_APP_PASSWORD)
        server.send_message(msg)
        server.quit()
    except Exception as e:
        print(f"メール送信中にエラーが発生しました: {e}")


# メインの関数
def send_email(file_path):
    title, body = process_txt_file(file_path)

    # ファイルが見つからなかった場合は処理を終了
    if title == "エラー":
        print("メール送信を中止しました。")
        return

    # メールを作成して送信
    msg = make_mime_text(
        mail_to=GMAIL_SEND_TO,
        subject=title,
        body=body
    )
    send_gmail(msg)
    print("メール送信成功！:", title)


def send_race_pred(race_day, race_id):
    text_path = os.path.join(paths.RACE_PREDICTION_TEXT_PATH, race_day.strftime("%Y%m%d"), f"{race_id}.txt")
    send_email(text_path)


# ── 馬券推奨付きメール ───────────────────────────────────────────

# 単勝・複勝推奨の「参考ROI」。平地は 9/5〜9/6 70R のバックテスト、
# 障害戦は障害戦専用モデルの前進評価（2021〜2026年 705R、推奨度＝単勝信頼度ごと）。
_SINGLE_ROI_REF = {
    "flat":   {"tan_dai": "350%", "fuku_dai": "151%", "tan_chu": "137%", "fuku_only": "143%"},
    "shogai": {"tan_dai": "83%",  "fuku_dai": "88%",  "tan_chu": "100%", "fuku_only": "-"},
}

# 障害戦の 3連複（MAR-hit 上位3頭・1点）の推奨度別 実績（前進評価 2021〜2026年 705R）
#   推奨度は他レースと同じ compute_consensus_confidence の単勝信頼度（tan_lv）をそのまま使う
#   （2027-01-02 に v3_score の二重カウントを直した後の数字。小は 2024〜2026年に 69.0% と落ちているため見送りのまま）
_SHOGAI_TRIO_REF = {
    "大": "回収92.1% 的中10.4%（279R）",
    "中": "回収115.7% 的中13.5%（156R）",
    "小": "回収91.0% 的中9.3%（270R）",
}


def _is_shogai_race(race_info_df):
    try:
        return "障" in str(race_info_df.iloc[0].get("race_type", ""))
    except Exception:
        return False


def _shogai_trio_lines(race_card_df, tan_lv, uma_map):
    """障害戦: 3連複（MAR-hit 上位3頭・1点）の推奨行を返す

    平地の馬連/3連複推奨（get_strategy）は平地のコース・距離ごとに決めた条件なので
    障害戦には使わない。障害戦は前進評価で一番安定していた「hit 上位3頭の3連複1点」を
    推奨度（単勝信頼度）付きで出す。推奨度「小」は実績が低いため見送り扱いにする。
    """
    import pandas as pd

    col = next((c for c in ["score_hitrate", "v3_score", "idx_hitrate"]
                if c in race_card_df.columns
                and pd.to_numeric(race_card_df[c], errors="coerce").notna().sum() >= 3), None)
    if col is None:
        return ["3連複(障害戦): 推奨なし（MAR-hit スコア未計算）"]
    d = race_card_df.assign(_s=pd.to_numeric(race_card_df[col], errors="coerce"))
    d = d[d["_s"].notna()].sort_values("_s", ascending=False)
    top3 = [int(pd.to_numeric(x, errors="coerce")) for x in d["馬番"].iloc[:3]]
    combo = "-".join(str(n) for n in sorted(top3))
    icon = {"大": "★★★", "中": "★★", "小": "★"}[tan_lv]
    ref = _SHOGAI_TRIO_REF[tan_lv]

    lines = [f"── 障害戦 3連複推奨 [推奨度 {tan_lv}{icon}] ──"]
    lines.append("馬: " + " / ".join(f"#{n} {uma_map.get(n, '?')}" for n in top3))
    if tan_lv == "小":
        lines.append(f"3連複(MAR-hit上位3頭 1点): {combo}  → 推奨度 小のため見送り")
        lines.append(f"参考: {ref}（障害戦 2021〜2026年 前進評価）")
    else:
        lines.append(f"3連複(MAR-hit上位3頭 1点): {combo}")
        lines.append("支出: 100円")
        lines.append(f"参考: {ref}（障害戦 推奨度{tan_lv} 2021〜2026年 前進評価）")
    return lines


def _make_betting_text(race_card_df, race_info_df):
    """馬券推奨テキストを生成して返す。推奨なし・エラーは「推奨馬券なし」行を含む文字列。

    信頼度 大/中/小 を先頭に表示し、単勝・複勝推奨もレベルに応じて付加する。
      単勝「大」: 単勝★★★ + 複勝★★★ + 馬連/3連複
      単勝「中」: 単勝★★  + 馬連/3連複  (複勝は見送り)
      単勝「小」/ 複勝「大」: 複勝★ + 馬連/3連複
      単勝「小」/ 複勝「中」以下: 馬連/3連複のみ
    """
    import pandas as pd
    from src.logic.betting.ticket_advisor import (
        recommend_score_based, SB_B_PARAMS, get_strategy, STRATEGY_ROI_REF,
        recommend_trifecta_strategy, compute_consensus_confidence,
    )

    if race_info_df is None or race_info_df.empty:
        return "推奨馬券なし（race_info 未取得）"
    if race_card_df is None or race_card_df.empty:
        return "推奨馬券なし（race_card 未取得）"
    if "score_hitrate" not in race_card_df.columns:
        return "推奨馬券なし（スコア未計算）"
    if pd.to_numeric(race_card_df["score_hitrate"], errors="coerce").isna().all():
        return "推奨馬券なし（スコア未計算）"

    # ── 複数モデル合意信頼度 ────────────────────────────────────
    conf = compute_consensus_confidence(race_card_df)
    tan_lv  = conf["tan_lv"]
    fuku_lv = conf["fuku_lv"]
    n_agree = conf["n_agree"]
    n_total = conf["n_total"]
    conf_v3 = conf["conf_v3"]
    honmei_uma = conf.get("honmei")

    # 馬番→馬名マップ
    uma_map = {}
    for _, row in race_card_df.iterrows():
        try:
            no = int(pd.to_numeric(row["馬番"], errors="coerce"))
            uma_map[no] = str(row["馬名"])
        except Exception:
            pass

    # 信頼度ヘッダー
    tan_icon  = {"大": "★★★", "中": "★★", "小": "★"}[tan_lv]
    fuku_icon = {"大": "★★★", "中": "★★", "小": "★"}[fuku_lv]
    conf_header = (
        f"── 信頼度  単勝:{tan_lv}{tan_icon}  複勝:{fuku_lv}{fuku_icon}"
        f"  [合意{n_agree}/{n_total}  MAR差={conf_v3:.3f}] ──"
    )

    is_shogai = _is_shogai_race(race_info_df)
    if is_shogai:
        conf_header += "  （障害戦モデル）"
    lines = [conf_header]
    roi = _SINGLE_ROI_REF["shogai" if is_shogai else "flat"]

    # ── 単勝・複勝推奨 ─────────────────────────────────────────
    if honmei_uma:
        honmei_no   = int(honmei_uma) if honmei_uma.isdigit() else None
        honmei_name = uma_map.get(honmei_no, "?") if honmei_no else "?"
        if tan_lv == "大":
            lines.append(f"◎ 単勝推奨 ★★★: {honmei_uma}番 {honmei_name}  (単勝ROI参考: {roi['tan_dai']})")
            lines.append(f"◎ 複勝推奨 ★★★: {honmei_uma}番 {honmei_name}  (複勝ROI参考: {roi['fuku_dai']})")
        elif tan_lv == "中":
            lines.append(f"◎ 単勝推奨 ★★: {honmei_uma}番 {honmei_name}  (単勝ROI参考: {roi['tan_chu']}  複勝は見送り)")
        elif fuku_lv == "大":
            lines.append(f"◎ 複勝推奨 ★: {honmei_uma}番 {honmei_name}  (複勝ROI参考: {roi['fuku_only']}  単勝は見送り)")
        else:
            lines.append(f"単複: 見送り（信頼度 単勝{tan_lv}/複勝{fuku_lv}）")

    # ── 障害戦: 平地用の馬連/3連複推奨の代わりに 3連複（MAR-hit 上位3頭）を出す ──
    if is_shogai:
        lines += _shogai_trio_lines(race_card_df, tan_lv, uma_map)
        return "\n".join(lines)

    row0   = race_info_df.iloc[0]
    rtype  = str(row0.get("race_type",    "?")).strip()
    ground = str(row0.get("ground_state", "?")).strip()
    clen_s = str(row0.get("course_len",   "0")).strip()
    try:
        clen = int(clen_s)
    except ValueError:
        clen = 0

    # ── 馬連/3連複 推奨（従来ロジック）────────────────────────
    try:
        rec_base = recommend_score_based(race_card_df, win_odds_col=None, **SB_B_PARAMS)
    except Exception:
        lines.append("馬連/3連複: 推奨なし（予測エラー）")
        return "\n".join(lines)
    if not rec_base:
        lines.append("馬連/3連複: 推奨なし")
        return "\n".join(lines)

    ap = rec_base.get("_meta", {}).get("axis_prob", 0)

    sname, params = get_strategy(rtype, ground, clen, ap)
    if sname is None:
        lines.append(f"馬連/3連複: 対象外（{rtype}{clen}m {ground} axis={ap*100:.0f}%）")
        return "\n".join(lines)
    try:
        rec = recommend_score_based(race_card_df, win_odds_col=None, **params)
    except Exception:
        lines.append("馬連/3連複: 推奨計算エラー")
        return "\n".join(lines)
    if not rec:
        lines.append("馬連/3連複: 推奨なし")
        return "\n".join(lines)
    rec.setdefault("_meta", {})["axis_prob"] = ap

    um_tickets = rec.get("馬連",  {}).get("tickets", [])
    tp_tickets = rec.get("3連複", {}).get("tickets", [])

    # 3連単独立推奨（道悪以外の戦略対象のみ）
    tfc_rec = None
    if sname != "道悪":
        try:
            tfc_rec = recommend_trifecta_strategy(race_card_df)
        except Exception:
            tfc_rec = None
    tfc_tickets = tfc_rec.get("tickets", []) if tfc_rec else []

    if not um_tickets and not tp_tickets:
        lines.append(f"馬連/3連複: 推奨なし（{sname} {rtype}{clen}m axis={ap*100:.0f}%）")
        return "\n".join(lines)

    mark = "★" if sname != "道悪" else "⚠"
    lines.append(f"── 馬連/3連複推奨 [{mark}{sname}  axis={ap*100:.0f}%] ──")

    ax_list = (rec.get("馬連") or rec.get("3連複") or {}).get("軸", [])
    if ax_list:
        ax_str = " + ".join(f"#{n} {uma_map.get(n, '?')}" for n in ax_list)
        lines.append(f"軸: {ax_str}")

    if um_tickets:
        method = rec.get("馬連", {}).get("選択方式", "")
        combos = [f"{t['組合せ'][0]}-{t['組合せ'][1]}" for t in um_tickets]
        lines.append(f"馬連({method}): {', '.join(combos)}")

    if tp_tickets:
        method = rec.get("3連複", {}).get("選択方式", "")
        combos = ["-".join(map(str, t["組合せ"])) for t in tp_tickets]
        lines.append(f"3連複({method}): {', '.join(combos)}")

    if tfc_tickets:
        tfc_ax = tfc_rec.get("軸", [])
        ax_str = " + ".join(f"#{n} {uma_map.get(n, '?')}" for n in tfc_ax)
        combos = ["→".join(map(str, t["組合せ"])) for t in tfc_tickets]
        lines.append(f"3連単(1着固定 軸{ax_str}): {', '.join(combos)}")

    main_cost = (len(um_tickets) + len(tp_tickets)) * 100
    tfc_cost  = len(tfc_tickets) * 100
    total_cost = main_cost + tfc_cost
    if tfc_cost:
        lines.append(f"支出: {main_cost}円(馬連+3連複) + {tfc_cost}円(3連単) = {total_cost}円")
    else:
        lines.append(f"支出: {total_cost}円")

    roi_ref = STRATEGY_ROI_REF.get(sname, "?")
    if sname == "道悪":
        lines.append(f"参考ROI: {roi_ref}（道悪 — 参考のみ、買い控え推奨）")
    else:
        tfc_note = "  3連単ROI参考: 1731%（戦略対象良馬場）" if tfc_tickets else ""
        lines.append(f"参考ROI: {roi_ref}（{sname} {rtype}{clen}m）{tfc_note}")

    return "\n".join(lines)


def send_race_pred_with_betting(race_day, race_id, race_card_df, race_info_df):
    """AI予想 + 馬券推奨を組み合わせてメール送信する。

    make_race_text で生成済みの予想テキストに馬券推奨を付加する。
    推奨なしの場合もその旨を本文に含める。

    Args:
        race_day (date): レース開催日
        race_id (str): race_id
        race_card_df (pd.DataFrame): make_race_card の戻り値
        race_info_df (pd.DataFrame): make_race_card の戻り値
    """
    # ── 予想テキスト ────────────────────────────────────────────
    text_path = os.path.join(
        paths.RACE_PREDICTION_TEXT_PATH, race_day.strftime("%Y%m%d"), f"{race_id}.txt"
    )
    pred_text = read_txt_file(text_path)

    # ── 馬券推奨テキスト ─────────────────────────────────────────
    try:
        betting_text = _make_betting_text(race_card_df, race_info_df)
    except Exception as e:
        betting_text = f"推奨馬券なし（エラー: {e}）"

    # 実際に馬券が推奨された場合のみ True
    # 単複推奨（★）または馬連/3連複推奨ヘッダーが存在する場合のみ推奨あり
    has_rec = (
        "── 馬連/3連複推奨" in betting_text
        or "推奨 ★" in betting_text
        # 障害戦の3連複推奨（推奨度 小の「見送り」は推奨なし扱い）
        or any(ln.startswith("3連複(MAR-hit上位3頭 1点)") and "見送り" not in ln
               for ln in betting_text.splitlines())
    )

    # ── 件名 ──────────────────────────────────────────────────────
    place_id = int(str(race_id)[4:6])
    race_no  = int(str(race_id)[10:12])
    venue    = NAME_LIST[place_id - 1]
    try:
        time_id_df = race_card_dataset_manager.get_race_time_id_list_df(race_day)
        row = time_id_df[time_id_df["race_id"] == str(race_id)]
        race_name = row.iloc[0]["race_name"] if not row.empty else ""
    except Exception:
        race_name = ""

    tag = "[推奨あり]" if has_rec else "[推奨なし]"
    subject = f"【競馬AI】{venue}{race_no}R {race_name} {tag}"

    body = pred_text + "\n\n" + betting_text

    msg = make_mime_text(mail_to=GMAIL_SEND_TO, subject=subject, body=body)
    send_gmail(msg)
    print(f"メール送信: {subject}")


_POST_ERROR_LOG = os.path.join(paths.PROJECT_ROOT, "logs", "post_errors.log")


def _log_post_error(context: str, e: Exception) -> None:
    """投稿失敗をログファイルに記録する。レートリミットは [RATE LIMIT] で識別する。"""
    is_rate_limit = isinstance(e, tweepy.errors.TooManyRequests)
    label = "[RATE LIMIT]" if is_rate_limit else "[ERROR]"
    line = (
        f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {label} {context}: "
        f"{e.__class__.__name__}: {e}\n"
    )
    print(line.rstrip())
    try:
        os.makedirs(os.path.dirname(_POST_ERROR_LOG), exist_ok=True)
        with open(_POST_ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


def post_text_error(e):
    """エラー時動作を記載する

    Args:
        e (Exception) : エラー内容
    """
    print(__name__ + ":" + __file__)
    print(f"{e.__class__.__name__}: {e}")


def post_text_data(text_path):
    """テキストを投稿する

    Args:
        text_path(str) : テキストのパス
    """
    # Twitterの認証
    client = tweepy.Client(
        consumer_key=X_API_KEY,
        consumer_secret=X_API_SECRET,
        access_token=X_ACCESS_TOKEN,
        access_token_secret=X_ACCESS_TOKEN_SECRET,
    )
    if os.path.isfile(text_path):
        fp = open(text_path, "r", encoding="utf-8")
        tweet_str = fp.read()
        try:
            # ツイートの実行
            client.create_tweet(text=tweet_str)
        except Exception as e:
            post_text_error(e)
            _log_post_error(os.path.basename(text_path), e)
            fp.close()
            raise Exception("post failed")
        fp.close()
    else:
        print("no text file")


def post_text(text):
    """文字列をそのまま投稿する

    post_text_dataはファイル（事前に保存済みの予想・回収率テキスト）経由だが、
    週末まとめ・週末プレビュー等、その場で組み立てた文章を投稿する用途では
    ファイルを経由せずこちらを使う。

    Args:
        text (str): 投稿する本文。
    """
    client = tweepy.Client(
        consumer_key=X_API_KEY,
        consumer_secret=X_API_SECRET,
        access_token=X_ACCESS_TOKEN,
        access_token_secret=X_ACCESS_TOKEN_SECRET,
    )
    try:
        client.create_tweet(text=text)
    except Exception as e:
        post_text_error(e)
        _log_post_error("post_text", e)
        raise Exception("post failed")


def post_text_with_image(text, image_path):
    """画像付きのテキストを投稿する（高配当的中ハイライト等で使う）

    メディアのアップロードはX API v1.1（tweepy.API、OAuth1UserHandler）でのみ
    対応しているため、v2のClient（テキスト投稿）と併用する
    （tweepyの公式な画像付きツイートの実装パターン）。

    Args:
        text (str): 投稿本文。
        image_path (str): アップロードする画像のパス。
    """
    auth = tweepy.OAuth1UserHandler(
        X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_TOKEN_SECRET,
    )
    api_v1 = tweepy.API(auth)
    client = tweepy.Client(
        consumer_key=X_API_KEY,
        consumer_secret=X_API_SECRET,
        access_token=X_ACCESS_TOKEN,
        access_token_secret=X_ACCESS_TOKEN_SECRET,
    )
    try:
        media = api_v1.media_upload(image_path)
        client.create_tweet(text=text, media_ids=[media.media_id])
    except Exception as e:
        post_text_error(e)
        _log_post_error(f"post_text_with_image({os.path.basename(image_path)})", e)
        raise Exception("post failed")
