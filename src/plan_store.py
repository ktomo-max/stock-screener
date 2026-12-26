"""監視リスト・トレードプラン（購入目安・損切ライン・利確目安）の管理モジュール。

データ永続化・バリデーション・シグナル判定・リスクリワード計算を
UI（app.py）から分離して保守性とテスト容易性を高める。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

JST = ZoneInfo("Asia/Tokyo")

STATUS_OPTIONS = ["監視中", "買付候補", "保有中", "見送り"]
PLAN_COLUMNS = [
    "code",
    "status",
    "entry_price",
    "stop_loss",
    "target_price",
    "shares",
    "avg_cost",
    "memo",
    "updated_at",
]


@dataclass(frozen=True)
class SignalResult:
    """現在値と価格ラインから算出されたステータス判定結果。"""

    label: str
    severity: str  # "danger" | "success" | "warning" | "info" | "neutral"


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """一時ファイル経由でCSVをアトミックに書き込み、中断時の破損を防ぐ。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    os.replace(tmp_path, path)


def _to_float_or_nan(value: Any) -> float:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return float("nan")
    try:
        num = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return num if np.isfinite(num) else float("nan")


def empty_plan_df() -> pd.DataFrame:
    """空のトレードプラン DataFrame を返す。"""
    return pd.DataFrame(columns=PLAN_COLUMNS)


def normalize_plan_df(df: pd.DataFrame) -> pd.DataFrame:
    """読み込んだ DataFrame を規定スキーマ・型に正規化する。"""
    if df is None or df.empty:
        return empty_plan_df()

    out = df.copy()
    for col in PLAN_COLUMNS:
        if col not in out.columns:
            out[col] = (
                np.nan
                if col in ("entry_price", "stop_loss", "target_price", "shares", "avg_cost")
                else ""
            )

    out["code"] = out["code"].fillna("").astype(str).str.strip().str.upper()
    out = out[out["code"] != ""].copy()

    out["status"] = out["status"].fillna("監視中").astype(str).str.strip()
    out.loc[~out["status"].isin(STATUS_OPTIONS), "status"] = "監視中"

    for col in ("entry_price", "stop_loss", "target_price", "avg_cost"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] <= 0, col] = np.nan

    out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
    out.loc[out["shares"] <= 0, "shares"] = np.nan

    out["memo"] = out["memo"].fillna("").astype(str).str.strip()
    out["updated_at"] = out["updated_at"].fillna("").astype(str).str.strip()

    out = out.drop_duplicates(subset=["code"], keep="last")
    return out[PLAN_COLUMNS].sort_values("code").reset_index(drop=True)


def load_trade_plans(path: Path) -> pd.DataFrame:
    """data/trade_plan.csv を安全に読み込む。"""
    if not path.exists() or path.stat().st_size == 0:
        return empty_plan_df()
    try:
        raw = pd.read_csv(
            path,
            dtype={"code": str, "status": str, "memo": str, "updated_at": str},
            encoding="utf-8-sig",
        )
        return normalize_plan_df(raw)
    except Exception:
        return empty_plan_df()


def save_trade_plans(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """正規化したトレードプランをアトミック保存して返す。"""
    normalized = normalize_plan_df(df)
    atomic_write_csv(normalized, path)
    return normalized


def calc_distance_pct(current: Any, level: Any) -> float:
    """現在値から指定ラインまでの乖離率(%)を返す。例: -3.5% は現在値より下。"""
    cur = _to_float_or_nan(current)
    lvl = _to_float_or_nan(level)
    if not np.isfinite(cur) or not np.isfinite(lvl) or cur <= 0:
        return float("nan")
    return round(((lvl - cur) / cur) * 100.0, 2)


def calc_risk_reward(entry: Any, stop_loss: Any, target: Any) -> float:
    """リスクリワード比 = (利確 - 購入目安) / (購入目安 - 損切) を計算する。"""
    e = _to_float_or_nan(entry)
    s = _to_float_or_nan(stop_loss)
    t = _to_float_or_nan(target)
    if not (np.isfinite(e) and np.isfinite(s) and np.isfinite(t)):
        return float("nan")
    risk = e - s
    reward = t - e
    if risk <= 0 or reward <= 0:
        return float("nan")
    return round(reward / risk, 2)


def classify_signal(
    current: Any,
    entry: Any,
    stop_loss: Any,
    target: Any,
    status: str = "監視中",
    near_threshold_pct: float = 5.0,
) -> SignalResult:
    """現在値と各価格ラインからアクション判定ラベルを返す。"""
    if status == "見送り":
        return SignalResult("見送り", "neutral")

    cur = _to_float_or_nan(current)
    e = _to_float_or_nan(entry)
    s = _to_float_or_nan(stop_loss)
    t = _to_float_or_nan(target)

    if not np.isfinite(cur) or cur <= 0:
        return SignalResult("データなし", "neutral")
    if np.isfinite(s) and cur <= s:
        return SignalResult("損切到達", "danger")
    if np.isfinite(t) and cur >= t:
        return SignalResult("利確圏", "info")
    if status == "保有中":
        return SignalResult("保有継続", "neutral")
    if np.isfinite(e) and cur <= e:
        return SignalResult("買いゾーン", "success")
    if np.isfinite(e):
        dist_from_entry = ((cur - e) / e) * 100.0
        if 0 < dist_from_entry <= near_threshold_pct:
            return SignalResult("買付接近", "warning")
    if np.isfinite(e) or np.isfinite(s) or np.isfinite(t):
        return SignalResult("様子見", "neutral")
    return SignalResult("未設定", "neutral")


def validate_plan_rows(df: pd.DataFrame) -> list[str]:
    """価格ラインの論理整合性を検証し、警告メッセージの一覧を返す。"""
    warnings: list[str] = []
    for _, row in df.iterrows():
        code = str(row.get("code", "")).strip()
        e = _to_float_or_nan(row.get("entry_price"))
        s = _to_float_or_nan(row.get("stop_loss"))
        t = _to_float_or_nan(row.get("target_price"))
        if np.isfinite(e) and np.isfinite(s) and s >= e:
            warnings.append(f"`{code}`: 損切ライン（{s:,.1f}）が購入目安（{e:,.1f}）以上になっています。")
        if np.isfinite(e) and np.isfinite(t) and t <= e:
            warnings.append(f"`{code}`: 利確目安（{t:,.1f}）が購入目安（{e:,.1f}）以下になっています。")
        if np.isfinite(s) and np.isfinite(t) and t <= s:
            warnings.append(f"`{code}`: 利確目安（{t:,.1f}）が損切ライン（{s:,.1f}）以下になっています。")
    return warnings


def build_plan_view_df(
    watchlist_df: pd.DataFrame,
    snapshot_df: pd.DataFrame,
    plan_df: pd.DataFrame,
) -> pd.DataFrame:
    """監視銘柄・最新株価・トレードプランを結合し、計算指標を付与する。"""
    base = watchlist_df[["code", "name", "sector"]].copy() if not watchlist_df.empty else pd.DataFrame(columns=["code", "name", "sector"])
    if not snapshot_df.empty:
        snap_cols = [c for c in ("code", "name", "sector", "close", "change_pct", "rsi14", "dividend_yield_pct") if c in snapshot_df.columns]
        snap_sub = snapshot_df[snap_cols].copy()
        if base.empty:
            base = snap_sub
        else:
            # watchlist に未設定の name/sector は snapshot で補完
            merged = base.merge(snap_sub, on="code", how="outer", suffixes=("", "_snap"))
            for col in ("name", "sector"):
                snap_col = f"{col}_snap"
                if snap_col in merged.columns:
                    merged[col] = merged[col].fillna("").astype(str).str.strip()
                    merged.loc[merged[col] == "", col] = merged[snap_col].fillna("").astype(str).str.strip()
                    merged = merged.drop(columns=[snap_col])
            base = merged
    else:
        base["close"] = np.nan
        base["change_pct"] = np.nan
        base["rsi14"] = np.nan
        base["dividend_yield_pct"] = np.nan

    norm_plan = normalize_plan_df(plan_df)
    view = base.merge(norm_plan, on="code", how="left")
    view["status"] = view["status"].fillna("監視中")
    view["memo"] = view["memo"].fillna("")
    view["updated_at"] = view["updated_at"].fillna("")

    signals: list[str] = []
    severities: list[str] = []
    entry_dists: list[float] = []
    stop_dists: list[float] = []
    target_dists: list[float] = []
    rrs: list[float] = []

    for _, row in view.iterrows():
        sig = classify_signal(
            current=row.get("close"),
            entry=row.get("entry_price"),
            stop_loss=row.get("stop_loss"),
            target=row.get("target_price"),
            status=str(row.get("status", "監視中")),
        )
        signals.append(sig.label)
        severities.append(sig.severity)
        entry_dists.append(calc_distance_pct(row.get("close"), row.get("entry_price")))
        stop_dists.append(calc_distance_pct(row.get("close"), row.get("stop_loss")))
        target_dists.append(calc_distance_pct(row.get("close"), row.get("target_price")))
        rrs.append(calc_risk_reward(row.get("entry_price"), row.get("stop_loss"), row.get("target_price")))

    view["signal"] = signals
    view["signal_severity"] = severities
    view["entry_dist_pct"] = entry_dists
    view["stop_dist_pct"] = stop_dists
    view["target_dist_pct"] = target_dists
    view["rr_ratio"] = rrs

    # 判定優先度（損切・買いゾーン・買付接近を上部に表示しやすくする）
    return view.sort_values("code").reset_index(drop=True)


def extract_edited_plans(edited_df: pd.DataFrame, existing_plan_df: pd.DataFrame) -> pd.DataFrame:
    """編集後のテーブルから設定済みプラン行のみ抽出し、更新日時を付与する。"""
    now_str = datetime.now(JST).isoformat(timespec="seconds")
    prev_norm = normalize_plan_df(existing_plan_df).set_index("code") if not existing_plan_df.empty else empty_plan_df().set_index("code")

    rows: list[dict[str, Any]] = []
    for _, row in edited_df.iterrows():
        code = str(row.get("code", "")).strip().upper()
        if not code:
            continue
        status = str(row.get("status", "監視中")).strip()
        e = _to_float_or_nan(row.get("entry_price"))
        s = _to_float_or_nan(row.get("stop_loss"))
        t = _to_float_or_nan(row.get("target_price"))
        shares = _to_float_or_nan(row.get("shares"))
        avg_cost = _to_float_or_nan(row.get("avg_cost"))
        memo = str(row.get("memo", "") or "").strip()

        has_content = (
            np.isfinite(e)
            or np.isfinite(s)
            or np.isfinite(t)
            or np.isfinite(shares)
            or np.isfinite(avg_cost)
            or bool(memo)
            or status != "監視中"
        )
        if not has_content:
            continue

        updated_at = now_str
        if code in prev_norm.index:
            prev = prev_norm.loc[code]
            same_num = lambda a, b: (np.isnan(a) and np.isnan(b)) or (a == b)
            if (
                prev["status"] == status
                and same_num(_to_float_or_nan(prev["entry_price"]), e)
                and same_num(_to_float_or_nan(prev["stop_loss"]), s)
                and same_num(_to_float_or_nan(prev["target_price"]), t)
                and same_num(_to_float_or_nan(prev.get("shares")), shares)
                and same_num(_to_float_or_nan(prev.get("avg_cost")), avg_cost)
                and str(prev["memo"] or "").strip() == memo
            ):
                updated_at = str(prev["updated_at"] or now_str)

        rows.append(
            {
                "code": code,
                "status": status if status in STATUS_OPTIONS else "監視中",
                "entry_price": e if np.isfinite(e) else np.nan,
                "stop_loss": s if np.isfinite(s) else np.nan,
                "target_price": t if np.isfinite(t) else np.nan,
                "shares": int(shares) if np.isfinite(shares) and shares > 0 else np.nan,
                "avg_cost": avg_cost if np.isfinite(avg_cost) and avg_cost > 0 else np.nan,
                "memo": memo,
                "updated_at": updated_at,
            }
        )

    return normalize_plan_df(pd.DataFrame(rows, columns=PLAN_COLUMNS))
