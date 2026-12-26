"""銘柄選定・セクター分析・資金管理・ポートフォリオ試算の純粋ロジックモジュール。"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

JST = ZoneInfo("Asia/Tokyo")

# ---------------------------------------------------------------------------
# プリセットスクリーナー定義
# ---------------------------------------------------------------------------
SCREENER_PRESETS: dict[str, dict[str, Any]] = {
    "高配当バリュー": {
        "description": "配当利回り 3.5%↑ × PBR 1.2倍↓ × PER 15倍↓",
        "include_missing": False,
        "use_per": True,
        "per_max": 15.0,
        "use_pbr": True,
        "pbr_max": 1.2,
        "use_div": True,
        "div_min": 3.5,
        "use_roe": False,
        "use_vol": False,
        "use_vol_ratio": False,
        "rsi_range": (0, 100),
    },
    "押し目狙い": {
        "description": "RSI(14) 35↓ × 75日移動平均線より上",
        "include_missing": False,
        "use_per": False,
        "use_pbr": False,
        "use_div": False,
        "use_roe": False,
        "use_vol": False,
        "use_vol_ratio": False,
        "rsi_range": (0, 35),
        "ma75_min": 0,
    },
    "初動・出来高急増": {
        "description": "出来高倍率 1.8倍↑ × 前日比 +2%↑",
        "include_missing": False,
        "use_per": False,
        "use_pbr": False,
        "use_div": False,
        "use_roe": False,
        "use_vol": False,
        "use_vol_ratio": True,
        "vol_ratio_min": 1.8,
        "min_change_pct": 2.0,
        "rsi_range": (0, 100),
    },
}


# ---------------------------------------------------------------------------
# 決算日カウントダウン
# ---------------------------------------------------------------------------
def calc_days_until_earnings(date_str: Any, today: date | None = None) -> int | None:
    """次回決算予定日（YYYY-MM-DD）までの日数を返す。過去・未設定なら None。"""
    if date_str is None or pd.isna(date_str):
        return None
    text = str(date_str).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        target = datetime.strptime(text[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    ref = today or datetime.now(JST).date()
    diff = (target - ref).days
    return diff if diff >= 0 else None


# ---------------------------------------------------------------------------
# 資金管理・購入株数カリキュレーター（日本株100株単元対応）
# ---------------------------------------------------------------------------
def calc_position_size(
    capital_yen: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    target_price: float | None = None,
    lot_size: int = 100,
) -> dict[str, Any]:
    """許容損失ベースおよび資金上限ベースで推奨購入株数を算出する。"""
    result: dict[str, Any] = {
        "valid": False,
        "error": "",
        "shares": 0,
        "investment_yen": 0.0,
        "max_loss_yen": 0.0,
        "max_loss_pct_of_capital": 0.0,
        "expected_profit_yen": float("nan"),
        "rr_ratio": float("nan"),
        "risk_per_share": 0.0,
    }
    if capital_yen <= 0:
        result["error"] = "投資資金は 0 円より大きく入力してください。"
        return result
    if entry_price <= 0:
        result["error"] = "購入目安は 0 円より大きく入力してください。"
        return result
    if stop_loss <= 0 or stop_loss >= entry_price:
        result["error"] = "損切ラインは購入目安より小さい正の金額にしてください。"
        return result
    if risk_pct <= 0:
        result["error"] = "許容損失率は 0% より大きく入力してください。"
        return result

    risk_per_share = entry_price - stop_loss
    allowed_loss = capital_yen * (risk_pct / 100.0)

    shares_by_risk = int(math.floor(allowed_loss / risk_per_share / lot_size)) * lot_size
    shares_by_cap = int(math.floor(capital_yen / entry_price / lot_size)) * lot_size
    shares = max(0, min(shares_by_risk, shares_by_cap))

    investment = shares * entry_price
    max_loss = shares * risk_per_share

    expected_profit = float("nan")
    rr_ratio = float("nan")
    if target_price is not None and np.isfinite(target_price) and target_price > entry_price:
        expected_profit = shares * (target_price - entry_price)
        rr_ratio = round((target_price - entry_price) / risk_per_share, 2)

    result.update(
        {
            "valid": True,
            "shares": shares,
            "investment_yen": investment,
            "max_loss_yen": max_loss,
            "max_loss_pct_of_capital": round((max_loss / capital_yen) * 100.0, 2),
            "expected_profit_yen": expected_profit,
            "rr_ratio": rr_ratio,
            "risk_per_share": round(risk_per_share, 2),
            "allowed_loss_yen": allowed_loss,
            "lot_size": lot_size,
        }
    )
    return result


# ---------------------------------------------------------------------------
# 今日の注目シグナル自動ピックアップ
# ---------------------------------------------------------------------------
def detect_today_signals(
    snapshot_df: pd.DataFrame,
    history_df: pd.DataFrame,
    earnings_warn_days: int = 14,
) -> list[dict[str, Any]]:
    """今日の注目シグナル（出来高急増・RSI売られすぎ・GC/DC・決算接近・52週高値圏）を抽出する。"""
    signals: list[dict[str, Any]] = []
    if snapshot_df.empty:
        return signals

    # ゴールデンクロス / デッドクロス判定用に各銘柄の直近2営業日を取り出す
    gc_codes: set[str] = set()
    dc_codes: set[str] = set()
    if not history_df.empty and {"code", "date", "ma25", "ma75"}.issubset(history_df.columns):
        hist_sorted = history_df.sort_values(["code", "date"])
        for code, grp in hist_sorted.groupby("code"):
            if len(grp) < 2:
                continue
            prev, curr = grp.iloc[-2], grp.iloc[-1]
            p25, p75 = prev["ma25"], prev["ma75"]
            c25, c75 = curr["ma25"], curr["ma75"]
            if pd.notna(p25) and pd.notna(p75) and pd.notna(c25) and pd.notna(c75):
                if p25 <= p75 and c25 > c75:
                    gc_codes.add(str(code))
                elif p25 >= p75 and c25 < c75:
                    dc_codes.add(str(code))

    for _, row in snapshot_df.iterrows():
        code = str(row.get("code", "")).strip()
        name = str(row.get("name", "")).strip() or code
        close = row.get("close")

        if code in gc_codes:
            signals.append({"kind": "ゴールデンクロス", "severity": "success", "code": code, "name": name, "detail": "25日線が75日線を上抜け"})
        if code in dc_codes:
            signals.append({"kind": "デッドクロス", "severity": "danger", "code": code, "name": name, "detail": "25日線が75日線を下抜け"})

        rsi = row.get("rsi14")
        if pd.notna(rsi) and float(rsi) <= 35:
            signals.append({"kind": "RSI売られすぎ", "severity": "warning", "code": code, "name": name, "detail": f"RSI {float(rsi):.1f}"})

        vol_ratio = row.get("volume_ratio_25d")
        if pd.notna(vol_ratio) and float(vol_ratio) >= 1.8:
            chg = row.get("change_pct")
            chg_txt = f" / {float(chg):+.2f}%" if pd.notna(chg) else ""
            signals.append({"kind": "出来高急増", "severity": "info", "code": code, "name": name, "detail": f"{float(vol_ratio):.2f}倍{chg_txt}"})

        high_dist = row.get("high_52w_dist_pct")
        if pd.notna(high_dist) and float(high_dist) >= -3.0:
            signals.append({"kind": "52週高値圏", "severity": "info", "code": code, "name": name, "detail": f"高値比 {float(high_dist):+.1f}%"})

        days_left = calc_days_until_earnings(row.get("next_earnings_date"))
        if days_left is not None and days_left <= earnings_warn_days:
            signals.append({"kind": "決算まもなく", "severity": "danger", "code": code, "name": name, "detail": f"あと{days_left}日 ({row.get('next_earnings_date')})"})

    return signals


# ---------------------------------------------------------------------------
# セクター（業種）別の強弱ランキング
# ---------------------------------------------------------------------------
def calc_sector_performance(history_df: pd.DataFrame) -> pd.DataFrame:
    """業種別の直近1日・1週間（5営業日）・1ヶ月（21営業日）の平均騰落率(%)を集計する。"""
    if history_df.empty or not {"code", "sector", "date", "close"}.issubset(history_df.columns):
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for code, grp in history_df.sort_values(["code", "date"]).groupby("code"):
        valid = grp.dropna(subset=["close"])
        if valid.empty:
            continue
        sector = str(valid["sector"].iloc[-1] or "").strip() or "未分類"
        last_close = float(valid["close"].iloc[-1])

        def _ret(offset: int) -> float:
            if len(valid) <= offset:
                return float("nan")
            base = float(valid["close"].iloc[-(offset + 1)])
            if base <= 0:
                return float("nan")
            return ((last_close - base) / base) * 100.0

        rows.append(
            {
                "code": code,
                "sector": sector,
                "ret_1d": _ret(1),
                "ret_1w": _ret(5),
                "ret_1m": _ret(21),
            }
        )

    if not rows:
        return pd.DataFrame()

    stock_ret = pd.DataFrame(rows)
    summary = (
        stock_ret.groupby("sector", as_index=False)
        .agg(
            銘柄数=("code", "nunique"),
            騰落1日=("ret_1d", "mean"),
            騰落1週間=("ret_1w", "mean"),
            騰落1ヶ月=("ret_1m", "mean"),
        )
        .sort_values("騰落1ヶ月", ascending=False)
        .reset_index(drop=True)
    )
    for col in ("騰落1日", "騰落1週間", "騰落1ヶ月"):
        summary[col] = summary[col].round(2)
    return summary


# ---------------------------------------------------------------------------
# 年間予想配当金 & 評価損益シミュレーター
# ---------------------------------------------------------------------------
def calc_portfolio_summary(
    plan_view_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """保有株数・取得単価が登録されている銘柄の評価損益と年間予想配当金を集計する。"""
    if plan_view_df.empty:
        return pd.DataFrame(), {
            "total_cost": 0.0,
            "total_value": 0.0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "total_annual_div": 0.0,
            "portfolio_yield_on_cost": 0.0,
        }

    held = plan_view_df[
        plan_view_df["shares"].notna()
        & (pd.to_numeric(plan_view_df["shares"], errors="coerce") > 0)
    ].copy()
    if held.empty:
        return pd.DataFrame(), {
            "total_cost": 0.0,
            "total_value": 0.0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "total_annual_div": 0.0,
            "portfolio_yield_on_cost": 0.0,
        }

    held["shares"] = pd.to_numeric(held["shares"], errors="coerce").fillna(0)
    held["avg_cost"] = pd.to_numeric(held["avg_cost"], errors="coerce").fillna(held["close"])
    held["close"] = pd.to_numeric(held["close"], errors="coerce").fillna(0)
    held["dividend_yield_pct"] = pd.to_numeric(held["dividend_yield_pct"], errors="coerce").fillna(0)

    held["cost_total"] = held["shares"] * held["avg_cost"]
    held["market_value"] = held["shares"] * held["close"]
    held["pnl_yen"] = held["market_value"] - held["cost_total"]
    held["pnl_pct"] = np.where(
        held["cost_total"] > 0, (held["pnl_yen"] / held["cost_total"]) * 100.0, 0.0
    ).round(2)
    held["annual_div_yen"] = (held["market_value"] * (held["dividend_yield_pct"] / 100.0)).round(0)
    held["yield_on_cost_pct"] = np.where(
        held["cost_total"] > 0, (held["annual_div_yen"] / held["cost_total"]) * 100.0, 0.0
    ).round(2)

    total_cost = float(held["cost_total"].sum())
    total_value = float(held["market_value"].sum())
    total_pnl = total_value - total_cost
    total_pnl_pct = round((total_pnl / total_cost) * 100.0, 2) if total_cost > 0 else 0.0
    total_annual_div = float(held["annual_div_yen"].sum())
    yoc = round((total_annual_div / total_cost) * 100.0, 2) if total_cost > 0 else 0.0

    return held, {
        "total_cost": total_cost,
        "total_value": total_value,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "total_annual_div": total_annual_div,
        "portfolio_yield_on_cost": yoc,
    }
