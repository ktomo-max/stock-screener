"""日本株データ取得・テクニカル指標計算・CSV保存スクリプト。

data/watchlist.csv に記載された銘柄の株価・出来高・財務指標・テクニカル指標を
yfinance から取得し、以下へ保存する。
- data/stock_history.csv   : (date, code) をキーに冪等更新する履歴データ
- data/latest_snapshot.csv : 銘柄ごとの最新営業日データを抽出したスナップショット
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# 定数設定
# ---------------------------------------------------------------------------
JST = ZoneInfo("Asia/Tokyo")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WATCHLIST_PATH = DATA_DIR / "watchlist.csv"
HISTORY_PATH = DATA_DIR / "stock_history.csv"
SNAPSHOT_PATH = DATA_DIR / "latest_snapshot.csv"

HISTORY_COLUMNS = [
    "date",
    "code",
    "name",
    "sector",
    "close",
    "volume",
    "change_pct",
    "per",
    "pbr",
    "dividend_yield_pct",
    "payout_ratio_pct",
    "market_cap",
    "roe_pct",
    "ma25",
    "ma75",
    "ma25_dev_pct",
    "ma75_dev_pct",
    "rsi14",
    "volume_ratio_25d",
    "high_52w_dist_pct",
    "low_52w_dist_pct",
    "next_earnings_date",
    "fetched_at",
]

DEFAULT_BACKFILL_DAYS = 180
MAX_RETRIES = 3
RETRY_BASE_DELAY = 3.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ヘルパー関数
# ---------------------------------------------------------------------------
def safe_float(value: Any, scale: float = 1.0, decimals: int | None = 2) -> float:
    """値を安全に float へ変換する（取得不可・無限大は NaN を返す）。"""
    if value is None:
        return np.nan
    try:
        num = float(value)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(num):
        return np.nan
    num *= scale
    return round(num, decimals) if decimals is not None else num


def normalize_dividend_yield_pct(info: dict[str, Any], close_price: float) -> float:
    """yfinance の配当利回り単位の揺れを吸収し、パーセント(%)で返す。

    yfinance はバージョンや銘柄によって小数 (例: 0.035) と % (例: 3.5) が
    混在する場合があるため、配当金実績・予想と終値からの算出値でクロスチェックする。
    """
    # 1. 配当金(rate) / 終値 から算出できる場合は最も信頼度が高い
    for rate_key in ("dividendRate", "trailingAnnualDividendRate"):
        rate = safe_float(info.get(rate_key), decimals=None)
        if np.isfinite(rate) and rate >= 0 and np.isfinite(close_price) and close_price > 0:
            calc_pct = (rate / close_price) * 100.0
            if 0.0 <= calc_pct <= 25.0:
                return round(calc_pct, 2)

    # 2. trailingAnnualDividendYield は原則小数表記（0.035 -> 3.5%）
    trailing_yield = safe_float(info.get("trailingAnnualDividendYield"), decimals=None)
    if np.isfinite(trailing_yield) and 0.0 <= trailing_yield <= 0.30:
        return round(trailing_yield * 100.0, 2)

    # 3. dividendYield は小数表記と%表記の両方があり得るため範囲で判定
    raw_yield = safe_float(info.get("dividendYield"), decimals=None)
    if np.isfinite(raw_yield) and raw_yield >= 0:
        if raw_yield <= 0.25:
            return round(raw_yield * 100.0, 2)
        if raw_yield <= 25.0:
            return round(raw_yield, 2)

    return np.nan


def normalize_per(info: dict[str, Any]) -> float:
    """実績PER (trailingPE) を優先し、欠損時は予想PER (forwardPE) を使用する。"""
    for key in ("trailingPE", "forwardPE"):
        val = safe_float(info.get(key), decimals=2)
        if np.isfinite(val) and val > 0:
            return val
    return np.nan


def normalize_payout_ratio_pct(info: dict[str, Any]) -> float:
    """配当性向をパーセント(%)で返す。異常値や欠損は NaN。"""
    raw = safe_float(info.get("payoutRatio"), scale=100.0, decimals=1)
    if np.isfinite(raw) and 0.0 <= raw <= 500.0:
        return raw
    return np.nan


def calc_52w_distances(
    info: dict[str, Any], close_price: float, hist: pd.DataFrame
) -> tuple[float, float]:
    """52週高値・安値からの乖離率(%)を返す（info欠損時は取得履歴でフォールバック）。"""
    if not np.isfinite(close_price) or close_price <= 0:
        return np.nan, np.nan

    high_52w = safe_float(info.get("fiftyTwoWeekHigh"), decimals=None)
    low_52w = safe_float(info.get("fiftyTwoWeekLow"), decimals=None)

    if (not np.isfinite(high_52w) or high_52w <= 0) and "High" in hist.columns:
        high_52w = safe_float(hist["High"].tail(252).max(), decimals=None)
    if (not np.isfinite(low_52w) or low_52w <= 0) and "Low" in hist.columns:
        low_52w = safe_float(hist["Low"].tail(252).min(), decimals=None)

    high_dist = (
        round(((close_price - high_52w) / high_52w) * 100.0, 2)
        if np.isfinite(high_52w) and high_52w > 0
        else np.nan
    )
    low_dist = (
        round(((close_price - low_52w) / low_52w) * 100.0, 2)
        if np.isfinite(low_52w) and low_52w > 0
        else np.nan
    )
    return high_dist, low_dist


def extract_next_earnings_date(info: dict[str, Any]) -> str:
    """info から次回決算予定日（YYYY-MM-DD, JST）を取得する。"""
    today = datetime.now(JST).date()
    candidates: list[str] = []
    for key in ("earningsTimestampStart", "earningsTimestamp", "earningsTimestampEnd"):
        ts = info.get(key)
        if ts is None:
            continue
        try:
            dt = datetime.fromtimestamp(float(ts), tz=JST).date()
            if dt >= today:
                candidates.append(dt.strftime("%Y-%m-%d"))
        except (TypeError, ValueError, OSError):
            continue
    return min(candidates) if candidates else ""


def calculate_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder法（指数平滑移動平均）で RSI(14) を計算する。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rsi = pd.Series(index=close.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    zero_loss = valid & (avg_loss == 0)
    zero_gain = valid & (avg_gain == 0)
    normal = valid & (avg_loss > 0) & (avg_gain > 0)

    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + avg_gain.loc[normal] / avg_loss.loc[normal]))
    rsi.loc[zero_loss & (avg_gain > 0)] = 100.0
    rsi.loc[zero_loss & zero_gain] = 50.0
    rsi.loc[zero_gain & (avg_loss > 0)] = 0.0
    return rsi.round(2)


def load_watchlist(path: Path = WATCHLIST_PATH) -> pd.DataFrame:
    """watchlist.csv を文字列コードのまま安全に読み込む。"""
    if not path.exists():
        raise FileNotFoundError(f"監視銘柄リストが見つかりません: {path}")

    df = pd.read_csv(
        path,
        dtype={"code": str, "name": str, "sector": str, "note": str},
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    if "code" not in df.columns:
        raise ValueError("watchlist.csv に必須カラム 'code' がありません。")

    df["code"] = df["code"].astype(str).str.strip().str.upper()
    df = df[df["code"] != ""].drop_duplicates(subset=["code"], keep="first").reset_index(drop=True)

    for col in ("name", "sector", "note"):
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].astype(str).str.strip()
    return df


def compute_indicators(hist: pd.DataFrame) -> pd.DataFrame:
    """OHLCV履歴データから各種テクニカル指標を計算する。"""
    df = hist.copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert(JST).tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    close = df["Close"].astype(float)
    volume = df["Volume"].fillna(0).astype(float)

    df["change_pct"] = (close.pct_change() * 100.0).round(2)
    df["ma25"] = close.rolling(window=25, min_periods=25).mean().round(2)
    df["ma75"] = close.rolling(window=75, min_periods=75).mean().round(2)
    df["ma25_dev_pct"] = (((close - df["ma25"]) / df["ma25"]) * 100.0).round(2)
    df["ma75_dev_pct"] = (((close - df["ma75"]) / df["ma75"]) * 100.0).round(2)
    df["rsi14"] = calculate_rsi_wilder(close, period=14)

    vol_ma25 = volume.rolling(window=25, min_periods=10).mean()
    df["volume_ratio_25d"] = (volume / vol_ma25.replace(0, np.nan)).round(2)
    return df


def fetch_single_ticker(
    code: str,
    display_name: str,
    sector: str,
    backfill: bool,
    backfill_days: int,
    fetched_at: str,
) -> list[dict[str, Any]]:
    """1銘柄のデータをリトライ付きで取得し、保存用レコードのリストを返す。"""
    yahoo_symbol = code if code.endswith(".T") else f"{code}.T"
    period = "1y" if backfill else "6mo"
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            ticker = yf.Ticker(yahoo_symbol)
            hist = ticker.history(period=period, interval="1d", auto_adjust=False)

            if hist is None or hist.empty or "Close" not in hist.columns:
                raise ValueError(f"株価履歴が空です ({yahoo_symbol})")

            hist = hist.dropna(subset=["Close"])
            if hist.empty:
                raise ValueError(f"有効な終値データがありません ({yahoo_symbol})")

            ind_df = compute_indicators(hist)

            # 財務指標は info から取得（失敗しても株価・テクニカルは保存する）
            info: dict[str, Any] = {}
            try:
                raw_info = ticker.info
                if isinstance(raw_info, dict):
                    info = raw_info
            except Exception as info_err:
                logger.warning("財務指標の取得に失敗 (%s): %s", yahoo_symbol, info_err)

            latest_row = ind_df.iloc[-1]
            latest_close = safe_float(latest_row["Close"], decimals=None)

            resolved_name = (
                display_name
                or str(info.get("longName") or info.get("shortName") or "").strip()
                or code
            )
            resolved_sector = sector or str(info.get("sector") or "").strip()

            high_52w_dist, low_52w_dist = calc_52w_distances(info, latest_close, hist)
            fundamentals = {
                "per": normalize_per(info),
                "pbr": safe_float(info.get("priceToBook"), decimals=2),
                "dividend_yield_pct": normalize_dividend_yield_pct(info, latest_close),
                "payout_ratio_pct": normalize_payout_ratio_pct(info),
                "market_cap": safe_float(info.get("marketCap"), decimals=0),
                "roe_pct": safe_float(info.get("returnOnEquity"), scale=100.0, decimals=2),
                "high_52w_dist_pct": high_52w_dist,
                "low_52w_dist_pct": low_52w_dist,
                "next_earnings_date": extract_next_earnings_date(info),
            }

            if backfill:
                cutoff = ind_df.index[-1] - timedelta(days=backfill_days)
                target_df = ind_df[ind_df.index >= cutoff]
            else:
                target_df = ind_df.iloc[[-1]]

            latest_date_str = ind_df.index[-1].strftime("%Y-%m-%d")
            records: list[dict[str, Any]] = []

            for idx, row in target_df.iterrows():
                date_str = idx.strftime("%Y-%m-%d")
                is_latest = date_str == latest_date_str
                vol_raw = row.get("Volume", 0)
                vol_int = int(vol_raw) if pd.notna(vol_raw) and np.isfinite(float(vol_raw)) else 0

                record = {
                    "date": date_str,
                    "code": code,
                    "name": resolved_name,
                    "sector": resolved_sector,
                    "close": safe_float(row.get("Close"), decimals=2),
                    "volume": vol_int,
                    "change_pct": safe_float(row.get("change_pct"), decimals=2),
                    # 過去日への将来情報リークを防ぐため、財務指標は最新営業日のみ記録する
                    "per": fundamentals["per"] if is_latest else np.nan,
                    "pbr": fundamentals["pbr"] if is_latest else np.nan,
                    "dividend_yield_pct": (
                        fundamentals["dividend_yield_pct"] if is_latest else np.nan
                    ),
                    "payout_ratio_pct": (
                        fundamentals["payout_ratio_pct"] if is_latest else np.nan
                    ),
                    "market_cap": fundamentals["market_cap"] if is_latest else np.nan,
                    "roe_pct": fundamentals["roe_pct"] if is_latest else np.nan,
                    "ma25": safe_float(row.get("ma25"), decimals=2),
                    "ma75": safe_float(row.get("ma75"), decimals=2),
                    "ma25_dev_pct": safe_float(row.get("ma25_dev_pct"), decimals=2),
                    "ma75_dev_pct": safe_float(row.get("ma75_dev_pct"), decimals=2),
                    "rsi14": safe_float(row.get("rsi14"), decimals=2),
                    "volume_ratio_25d": safe_float(row.get("volume_ratio_25d"), decimals=2),
                    "high_52w_dist_pct": (
                        fundamentals["high_52w_dist_pct"] if is_latest else np.nan
                    ),
                    "low_52w_dist_pct": (
                        fundamentals["low_52w_dist_pct"] if is_latest else np.nan
                    ),
                    "next_earnings_date": (
                        fundamentals["next_earnings_date"] if is_latest else ""
                    ),
                    "fetched_at": fetched_at,
                }
                records.append(record)

            return records

        except Exception as err:
            last_error = err
            if attempt < MAX_RETRIES:
                wait_sec = RETRY_BASE_DELAY * (2 ** (attempt - 1)) + random.uniform(0.5, 1.5)
                logger.warning(
                    "取得失敗 (%s) [%d/%d]: %s — %.1f秒後にリトライします",
                    yahoo_symbol,
                    attempt,
                    MAX_RETRIES,
                    err,
                    wait_sec,
                )
                time.sleep(wait_sec)

    raise RuntimeError(f"{yahoo_symbol} の取得に {MAX_RETRIES} 回失敗しました: {last_error}")


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """一時ファイル経由でCSVをアトミックに書き込み、中断時の破損を防ぐ。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    os.replace(tmp_path, path)


def upsert_history_and_snapshot(
    new_records: list[dict[str, Any]],
    history_path: Path = HISTORY_PATH,
    snapshot_path: Path = SNAPSHOT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(date, code) をキーに履歴CSVを冪等更新し、最新スナップショットCSVを再生成する。"""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(new_records, columns=HISTORY_COLUMNS)

    if history_path.exists() and history_path.stat().st_size > 0:
        existing_df = pd.read_csv(
            history_path,
            dtype={"date": str, "code": str, "name": str, "sector": str, "fetched_at": str},
            encoding="utf-8-sig",
        )
        for col in HISTORY_COLUMNS:
            if col not in existing_df.columns:
                existing_df[col] = np.nan
        existing_df = existing_df[HISTORY_COLUMNS]
        existing_df["code"] = existing_df["code"].astype(str).str.strip().str.upper()
        existing_df["date"] = existing_df["date"].astype(str).str.strip()

        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df.copy()

    # 同一 (date, code) の重複は最新取得結果で上書き
    combined_df = combined_df.drop_duplicates(subset=["date", "code"], keep="last")
    combined_df = combined_df.sort_values(["date", "code"]).reset_index(drop=True)
    atomic_write_csv(combined_df, history_path)

    # 銘柄ごとに最新営業日の1行を抽出してスナップショット保存
    snapshot_df = (
        combined_df.sort_values(["code", "date"])
        .groupby("code", as_index=False)
        .tail(1)
        .sort_values("code")
        .reset_index(drop=True)
    )
    atomic_write_csv(snapshot_df, snapshot_path)

    return combined_df, snapshot_df


def run_fetch(
    backfill: bool = False,
    backfill_days: int = DEFAULT_BACKFILL_DAYS,
    auto_backfill: bool = True,
    min_sleep: float = 1.5,
    max_sleep: float = 3.0,
) -> dict[str, Any]:
    """全監視銘柄を取得してCSVを更新し、実行サマリーを返す。"""
    watchlist = load_watchlist()
    if watchlist.empty:
        raise ValueError("watchlist.csv に有効な銘柄がありません。")

    history_missing = (not HISTORY_PATH.exists()) or HISTORY_PATH.stat().st_size == 0
    do_backfill = backfill or (auto_backfill and history_missing)

    if do_backfill and not backfill:
        logger.info("履歴ファイルが未作成のため、初回バックフィル（過去%d日）を実行します。", backfill_days)

    fetched_at = datetime.now(JST).isoformat(timespec="seconds")
    all_records: list[dict[str, Any]] = []
    succeeded_codes: list[str] = []
    failed_codes: list[tuple[str, str]] = []
    total = len(watchlist)

    logger.info("取得開始: 対象=%d銘柄, バックフィル=%s", total, "ON" if do_backfill else "OFF")

    for idx, row in watchlist.iterrows():
        code = row["code"]
        name = row["name"]
        sector = row["sector"]
        logger.info("[%d/%d] %s (%s) を取得中...", idx + 1, total, code, name or "名前未設定")

        try:
            records = fetch_single_ticker(
                code=code,
                display_name=name,
                sector=sector,
                backfill=do_backfill,
                backfill_days=backfill_days,
                fetched_at=fetched_at,
            )
            all_records.extend(records)
            succeeded_codes.append(code)
            logger.info("  -> 成功 (%d件)", len(records))
        except Exception as err:
            failed_codes.append((code, str(err)))
            logger.error("  -> スキップ (%s): %s", code, err)

        if idx < total - 1 and max_sleep > 0:
            sleep_sec = random.uniform(min(min_sleep, max_sleep), max_sleep)
            time.sleep(sleep_sec)

    if not all_records:
        raise RuntimeError("すべての銘柄のデータ取得に失敗しました。CSVは更新しませんでした。")

    combined_df, snapshot_df = upsert_history_and_snapshot(all_records)
    logger.info(
        "保存完了: 成功=%d銘柄, 失敗=%d銘柄, 履歴総行数=%d, スナップショット銘柄数=%d",
        len(succeeded_codes),
        len(failed_codes),
        len(combined_df),
        len(snapshot_df),
    )

    return {
        "succeeded": succeeded_codes,
        "failed": failed_codes,
        "records_saved": len(all_records),
        "history_rows": len(combined_df),
        "snapshot_rows": len(snapshot_df),
        "backfill_used": do_backfill,
        "fetched_at": fetched_at,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="日本株データ取得・CSV保存スクリプト")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="過去データ（株価・テクニカル指標）を一括取得して履歴を埋める",
    )
    parser.add_argument(
        "--backfill-days",
        type=int,
        default=DEFAULT_BACKFILL_DAYS,
        help=f"バックフィルする日数（カレンダー日、既定: {DEFAULT_BACKFILL_DAYS}）",
    )
    parser.add_argument(
        "--no-auto-backfill",
        action="store_true",
        help="履歴CSV未作成時の自動バックフィルを無効化する",
    )
    parser.add_argument(
        "--min-sleep",
        type=float,
        default=1.5,
        help="銘柄リクエスト間の最小待機秒数（既定: 1.5）",
    )
    parser.add_argument(
        "--max-sleep",
        type=float,
        default=3.0,
        help="銘柄リクエスト間の最大待機秒数（既定: 3.0）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run_fetch(
            backfill=args.backfill,
            backfill_days=args.backfill_days,
            auto_backfill=not args.no_auto_backfill,
            min_sleep=args.min_sleep,
            max_sleep=args.max_sleep,
        )
        if summary["failed"]:
            logger.warning(
                "一部銘柄の取得に失敗しました: %s",
                ", ".join(code for code, _ in summary["failed"]),
            )
        return 0
    except Exception as err:
        logger.critical("処理が異常終了しました: %s", err)
        return 1


if __name__ == "__main__":
    sys.exit(main())
