"""日本株スクリーニング＆分析ダッシュボード（Streamlit）。

data/latest_snapshot.csv と data/stock_history.csv を読み込み、
サイドバーのスクリーニング条件による絞り込み、一覧・分析・個別詳細表示を行う。
"""

from __future__ import annotations

from datetime import datetime
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fetch_data import (
    DEFAULT_BACKFILL_DAYS,
    JST,
    atomic_write_csv,
    fetch_single_ticker,
    upsert_history_and_snapshot,
)
from src.analytics import (
    SCREENER_PRESETS,
    calc_days_until_earnings,
    calc_portfolio_summary,
    calc_position_size,
    calc_sector_performance,
    detect_today_signals,
)
from src.plan_store import (
    STATUS_OPTIONS,
    build_plan_view_df,
    extract_edited_plans,
    load_trade_plans,
    normalize_plan_df,
    save_trade_plans,
    validate_plan_rows,
)

# ---------------------------------------------------------------------------
# パス・定数定義
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WATCHLIST_PATH = DATA_DIR / "watchlist.csv"
FAVORITES_PATH = DATA_DIR / "favorites.csv"
TRADE_PLAN_PATH = DATA_DIR / "trade_plan.csv"
SNAPSHOT_PATH = DATA_DIR / "latest_snapshot.csv"
HISTORY_PATH = DATA_DIR / "stock_history.csv"
FETCH_SCRIPT = BASE_DIR / "fetch_data.py"
WATCHLIST_COLUMNS = ["code", "name", "sector", "note"]

NUMERIC_COLS = [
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
]

DISPLAY_COL_LABELS = {
    "date": "基準日",
    "code": "コード",
    "name": "銘柄名",
    "sector": "業種",
    "close": "終値(円)",
    "volume": "出来高",
    "change_pct": "前日比(%)",
    "per": "PER(倍)",
    "pbr": "PBR(倍)",
    "dividend_yield_pct": "配当利回り(%)",
    "payout_ratio_pct": "配当性向(%)",
    "market_cap_oku": "時価総額(億円)",
    "roe_pct": "ROE(%)",
    "ma25_dev_pct": "25日乖離率(%)",
    "ma75_dev_pct": "75日乖離率(%)",
    "rsi14": "RSI(14)",
    "volume_ratio_25d": "出来高倍率(25日)",
    "high_52w_dist_pct": "52週高値比(%)",
    "low_52w_dist_pct": "52週安値比(%)",
    "next_earnings_date": "次回決算日",
}


# ---------------------------------------------------------------------------
# 環境判定・データ読み込み
# ---------------------------------------------------------------------------
def is_cloud_environment() -> bool:
    """Streamlit Community Cloud 等のクラウド実行環境かどうかを判定する。"""
    if os.environ.get("IS_CLOUD", "").lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("STREAMLIT_SHARING_MODE"):
        return True
    if Path("/mount/src").exists():
        return True
    if os.environ.get("HOSTNAME", "").startswith("streamlit"):
        return True
    return False


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """CSV読み込み後の型整形と表示用補助列の付与を行う。"""
    out = df.copy()
    for col in ("date", "code", "name", "sector", "fetched_at"):
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).str.strip()
    if "code" in out.columns:
        out["code"] = out["code"].str.upper()

    for col in NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "market_cap" in out.columns:
        out["market_cap_oku"] = (out["market_cap"] / 1e8).round(1)
    else:
        out["market_cap_oku"] = pd.NA
    return out


@st.cache_data(show_spinner=False)
def load_csv(path_str: str, mtime: float) -> pd.DataFrame:
    """CSVをキャッシュ付きで読み込む（ファイル更新時刻をキャッシュキーに含める）。"""
    df = pd.read_csv(
        path_str,
        dtype={"date": str, "code": str, "name": str, "sector": str, "fetched_at": str},
        encoding="utf-8-sig",
    )
    return _prepare_dataframe(df)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """最新スナップショットと履歴CSVを読み込む。存在しない場合は空DataFrameを返す。"""
    snapshot_df = (
        load_csv(str(SNAPSHOT_PATH), SNAPSHOT_PATH.stat().st_mtime)
        if SNAPSHOT_PATH.exists() and SNAPSHOT_PATH.stat().st_size > 0
        else pd.DataFrame()
    )
    history_df = (
        load_csv(str(HISTORY_PATH), HISTORY_PATH.stat().st_mtime)
        if HISTORY_PATH.exists() and HISTORY_PATH.stat().st_size > 0
        else pd.DataFrame()
    )
    return snapshot_df, history_df


# ---------------------------------------------------------------------------
# スクリーニング処理
# ---------------------------------------------------------------------------
def apply_range_filter(
    df: pd.DataFrame,
    col: str,
    low: float | None = None,
    high: float | None = None,
    include_missing: bool = True,
) -> pd.Series:
    """指定列の上下限フィルタを boolean Series で返す（欠損値の扱いを制御可能）。"""
    if col not in df.columns:
        return pd.Series(True, index=df.index)

    series = pd.to_numeric(df[col], errors="coerce")
    mask = pd.Series(True, index=df.index)
    if low is not None:
        mask &= series >= low
    if high is not None:
        mask &= series <= high

    if include_missing:
        mask |= series.isna()
    else:
        mask &= series.notna()
    return mask


def _read_favorites_from_query_params() -> set[str] | None:
    """URLクエリパラメータ ?fav=CODE1,CODE2 からお気に入りを読み込む。未指定なら None。"""
    if "fav" not in st.query_params:
        return None
    raw = str(st.query_params.get("fav", "") or "")
    return {c.strip().upper() for c in raw.split(",") if c.strip()}


def _write_favorites_to_query_params(favs: set[str]) -> None:
    """お気に入りをURLクエリパラメータ ?fav=... に自動同期する。"""
    if favs:
        st.query_params["fav"] = ",".join(sorted(favs))
    elif "fav" in st.query_params:
        del st.query_params["fav"]


def get_favorites() -> set[str]:
    """セッション状態・URLパラメータ・data/favorites.csv からお気に入り銘柄コード集合を取得する。"""
    if "favorites" not in st.session_state:
        qp_favs = _read_favorites_from_query_params()
        if qp_favs is not None:
            favs = qp_favs
        else:
            favs = set()
            if FAVORITES_PATH.exists() and FAVORITES_PATH.stat().st_size > 0:
                try:
                    df = pd.read_csv(FAVORITES_PATH, dtype={"code": str}, encoding="utf-8-sig")
                    if "code" in df.columns:
                        favs = {
                            c.strip().upper()
                            for c in df["code"].fillna("").astype(str).tolist()
                            if c.strip()
                        }
                except Exception:
                    favs = set()
        st.session_state["favorites"] = favs
    return st.session_state["favorites"]


def save_favorites(favs: set[str]) -> bool:
    """お気に入り集合を更新する。URLに自動同期し、ローカルでは favorites.csv にも保存する。"""
    cleaned = {c.strip().upper() for c in favs if c.strip()}
    st.session_state["favorites"] = cleaned
    _write_favorites_to_query_params(cleaned)
    if is_cloud_environment():
        return False
    fav_df = pd.DataFrame({"code": sorted(cleaned)})
    atomic_write_csv(fav_df, FAVORITES_PATH)
    return True


def toggle_favorite(code: str) -> None:
    """指定銘柄のお気に入り状態を反転して保存する。"""
    code_norm = code.strip().upper()
    favs = set(get_favorites())
    if code_norm in favs:
        favs.remove(code_norm)
    else:
        favs.add(code_norm)
    save_favorites(favs)


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """サイドバー条件で DataFrame を絞り込む。"""
    if df.empty:
        return df

    inc_na = filters["include_missing"]
    mask = pd.Series(True, index=df.index)

    if filters["use_per"]:
        mask &= apply_range_filter(df, "per", high=filters["per_max"], include_missing=inc_na)
    if filters["use_pbr"]:
        mask &= apply_range_filter(df, "pbr", high=filters["pbr_max"], include_missing=inc_na)
    if filters["use_div"]:
        mask &= apply_range_filter(
            df, "dividend_yield_pct", low=filters["div_min"], include_missing=inc_na
        )
    if filters["use_roe"]:
        mask &= apply_range_filter(df, "roe_pct", low=filters["roe_min"], include_missing=inc_na)
    if filters["use_vol"]:
        mask &= apply_range_filter(df, "volume", low=filters["vol_min"], include_missing=inc_na)
    if filters["use_vol_ratio"]:
        mask &= apply_range_filter(
            df, "volume_ratio_25d", low=filters["vol_ratio_min"], include_missing=inc_na
        )

    mask &= apply_range_filter(
        df,
        "rsi14",
        low=filters["rsi_range"][0],
        high=filters["rsi_range"][1],
        include_missing=inc_na,
    )
    mask &= apply_range_filter(
        df,
        "ma25_dev_pct",
        low=filters["ma25_range"][0],
        high=filters["ma25_range"][1],
        include_missing=inc_na,
    )
    mask &= apply_range_filter(
        df,
        "ma75_dev_pct",
        low=filters["ma75_range"][0],
        high=filters["ma75_range"][1],
        include_missing=inc_na,
    )

    if filters["sectors"]:
        mask &= df["sector"].isin(filters["sectors"])

    if filters.get("favorites_only"):
        favs = get_favorites()
        mask &= df["code"].isin(favs)

    if filters.get("min_change_pct") is not None and "change_pct" in df.columns:
        mask &= apply_range_filter(
            df, "change_pct", low=filters["min_change_pct"], include_missing=inc_na
        )

    return df[mask].copy()


# ---------------------------------------------------------------------------
# UI補助関数
# ---------------------------------------------------------------------------
def fmt_metric(value, suffix: str = "", decimals: int = 2, comma: bool = False) -> str:
    """指標カードの値を整形する（欠損時は '—'）。"""
    if value is None or pd.isna(value):
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if comma:
        return f"{num:,.{decimals}f}{suffix}"
    return f"{num:.{decimals}f}{suffix}"


def render_sidebar(snapshot_df: pd.DataFrame, history_df: pd.DataFrame) -> dict:
    """サイドバーのスクリーニングUIとローカル更新ボタンを描画する。"""
    st.sidebar.header("スクリーニング条件")

    # プリセットスクリーナー（ワンクリック戦略）
    st.sidebar.caption("ワンクリック戦略プリセット")
    preset_choice = st.sidebar.radio(
        "プリセット",
        options=["カスタム", *SCREENER_PRESETS.keys()],
        index=0,
        label_visibility="collapsed",
        key="preset_choice",
    )
    active_preset = SCREENER_PRESETS.get(preset_choice)
    if active_preset:
        st.sidebar.info(f"適用中: {active_preset['description']}")

    fav_count = len(get_favorites())
    favorites_only = st.sidebar.toggle(
        f"お気に入りのみ表示（★ {fav_count}）",
        value=False,
        help="★マークを付けた銘柄だけに絞り込みます。",
    )

    include_missing = st.sidebar.toggle(
        "欠損値（NaN）を含む銘柄も表示する",
        value=True if not active_preset else active_preset.get("include_missing", True),
        help="赤字・成長株などで PER / ROE / 配当利回りが取得できない銘柄を除外せず表示します。",
        key=f"inc_na_{preset_choice}",
    )

    st.sidebar.subheader("ファンダメンタル指標")
    use_per = st.sidebar.checkbox(
        "PER 上限で絞る",
        value=active_preset.get("use_per", False) if active_preset else False,
        key=f"use_per_{preset_choice}",
    )
    per_max = st.sidebar.number_input(
        "PER 上限（倍）",
        min_value=0.0,
        max_value=500.0,
        value=float(active_preset.get("per_max", 20.0)) if active_preset else 20.0,
        step=1.0,
        disabled=not use_per,
        key=f"per_max_{preset_choice}",
    )

    use_pbr = st.sidebar.checkbox(
        "PBR 上限で絞る",
        value=active_preset.get("use_pbr", False) if active_preset else False,
        key=f"use_pbr_{preset_choice}",
    )
    pbr_max = st.sidebar.number_input(
        "PBR 上限（倍）",
        min_value=0.0,
        max_value=50.0,
        value=float(active_preset.get("pbr_max", 2.0)) if active_preset else 2.0,
        step=0.1,
        disabled=not use_pbr,
        key=f"pbr_max_{preset_choice}",
    )

    use_div = st.sidebar.checkbox(
        "配当利回り 下限で絞る",
        value=active_preset.get("use_div", False) if active_preset else False,
        key=f"use_div_{preset_choice}",
    )
    div_min = st.sidebar.number_input(
        "配当利回り 下限（%）",
        min_value=0.0,
        max_value=20.0,
        value=float(active_preset.get("div_min", 3.0)) if active_preset else 3.0,
        step=0.1,
        disabled=not use_div,
        key=f"div_min_{preset_choice}",
    )

    use_roe = st.sidebar.checkbox(
        "ROE 下限で絞る",
        value=active_preset.get("use_roe", False) if active_preset else False,
        key=f"use_roe_{preset_choice}",
    )
    roe_min = st.sidebar.number_input(
        "ROE 下限（%）",
        min_value=-100.0,
        max_value=100.0,
        value=10.0,
        step=1.0,
        disabled=not use_roe,
        key=f"roe_min_{preset_choice}",
    )

    use_vol = st.sidebar.checkbox("出来高 下限で絞る", value=False)
    vol_min = st.sidebar.number_input(
        "出来高 下限（株）",
        min_value=0,
        max_value=100_000_000,
        value=100_000,
        step=50_000,
        disabled=not use_vol,
    )

    use_vol_ratio = st.sidebar.checkbox(
        "出来高倍率（25日）下限で絞る",
        value=active_preset.get("use_vol_ratio", False) if active_preset else False,
        key=f"use_vr_{preset_choice}",
    )
    vol_ratio_min = st.sidebar.number_input(
        "出来高倍率 下限（倍）",
        min_value=0.0,
        max_value=20.0,
        value=float(active_preset.get("vol_ratio_min", 1.0)) if active_preset else 1.0,
        step=0.1,
        disabled=not use_vol_ratio,
        key=f"vr_min_{preset_choice}",
    )

    def _dynamic_bounds(col: str, default_low: int, default_high: int) -> tuple[int, int]:
        source_df = history_df if not history_df.empty else snapshot_df
        if source_df.empty or col not in source_df.columns:
            return default_low, default_high
        valid = pd.to_numeric(source_df[col], errors="coerce").dropna()
        if valid.empty:
            return default_low, default_high
        low = min(default_low, int(math.floor(valid.min() / 10.0) * 10))
        high = max(default_high, int(math.ceil(valid.max() / 10.0) * 10))
        return low, high

    ma25_lo, ma25_hi = _dynamic_bounds("ma25_dev_pct", -50, 50)
    ma75_lo, ma75_hi = _dynamic_bounds("ma75_dev_pct", -60, 60)

    default_rsi = tuple(active_preset.get("rsi_range", (0, 100))) if active_preset else (0, 100)
    default_ma75_lo = int(active_preset["ma75_min"]) if active_preset and "ma75_min" in active_preset else ma75_lo
    default_ma75_lo = max(ma75_lo, min(default_ma75_lo, ma75_hi))

    st.sidebar.subheader("テクニカル指標")
    rsi_range = st.sidebar.slider(
        "RSI(14) 範囲",
        min_value=0,
        max_value=100,
        value=default_rsi,
        step=1,
        key=f"rsi_{preset_choice}",
    )
    ma25_range = st.sidebar.slider(
        "25日移動平均乖離率（%）",
        min_value=ma25_lo,
        max_value=ma25_hi,
        value=(ma25_lo, ma25_hi),
        step=1,
        key=f"ma25_{preset_choice}",
    )
    ma75_range = st.sidebar.slider(
        "75日移動平均乖離率（%）",
        min_value=ma75_lo,
        max_value=ma75_hi,
        value=(default_ma75_lo, ma75_hi),
        step=1,
        key=f"ma75_{preset_choice}",
    )

    sectors_available = (
        sorted(s for s in snapshot_df["sector"].dropna().unique().tolist() if s)
        if not snapshot_df.empty and "sector" in snapshot_df.columns
        else []
    )
    selected_sectors = st.sidebar.multiselect("業種で絞り込み（任意）", options=sectors_available)

    st.sidebar.divider()
    st.sidebar.subheader("データ更新")

    if is_cloud_environment():
        st.sidebar.info(
            "Streamlit Community Cloud 上では手動更新ボタンは無効化されています。"
            "データは GitHub Actions（平日18:17 JST）で自動更新されます。"
        )
    else:
        backfill_opt = st.sidebar.checkbox(
            "過去6ヶ月分も再取得する（--backfill）",
            value=False,
            help="初回や履歴を補完したい場合にチェックしてください。通常更新より時間がかかります。",
        )
        if st.sidebar.button("今すぐデータ更新", use_container_width=True, type="primary"):
            cmd = [sys.executable, str(FETCH_SCRIPT)]
            if backfill_opt:
                cmd.append("--backfill")
            with st.sidebar.status("yfinance からデータを取得中...", expanded=True) as status:
                result = subprocess.run(
                    cmd,
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if result.returncode == 0:
                    st.cache_data.clear()
                    status.update(label="データ更新が完了しました", state="complete", expanded=False)
                    st.rerun()
                else:
                    status.update(label="データ更新に失敗しました", state="error", expanded=True)
                    st.code(result.stderr or result.stdout or "エラー詳細なし")

    return {
        "include_missing": include_missing,
        "favorites_only": favorites_only,
        "use_per": use_per,
        "per_max": per_max,
        "use_pbr": use_pbr,
        "pbr_max": pbr_max,
        "use_div": use_div,
        "div_min": div_min,
        "use_roe": use_roe,
        "roe_min": roe_min,
        "use_vol": use_vol,
        "vol_min": vol_min,
        "use_vol_ratio": use_vol_ratio,
        "vol_ratio_min": vol_ratio_min,
        "rsi_range": rsi_range,
        "ma25_range": ma25_range,
        "ma75_range": ma75_range,
        "sectors": selected_sectors,
        "min_change_pct": active_preset.get("min_change_pct") if active_preset else None,
    }


def render_list_tab(
    snapshot_df: pd.DataFrame, filtered_df: pd.DataFrame, history_df: pd.DataFrame
) -> None:
    """【一覧】タブを描画する。"""
    col1, col2, col3, col4 = st.columns(4)
    latest_date = (
        snapshot_df["date"].max() if not snapshot_df.empty and "date" in snapshot_df.columns else "—"
    )
    avg_rsi = (
        filtered_df["rsi14"].mean()
        if not filtered_df.empty and "rsi14" in filtered_df.columns
        else None
    )
    col1.metric("最新営業日", latest_date)
    col2.metric("登録銘柄数", f"{len(snapshot_df)} 銘柄")
    col3.metric("条件合致数", f"{len(filtered_df)} 銘柄")
    col4.metric("合致銘柄 平均RSI(14)", fmt_metric(avg_rsi, decimals=1))

    # 今日の注目シグナル自動ピックアップ
    today_signals = detect_today_signals(snapshot_df, history_df)
    if today_signals:
        with st.expander(f"今日の注目シグナル（{len(today_signals)}件）", expanded=True):
            sig_colors = {
                "danger": ("#ef4444", "rgba(239,68,68,0.12)"),
                "warning": ("#f59e0b", "rgba(245,158,11,0.12)"),
                "success": ("#22c55e", "rgba(34,197,94,0.12)"),
                "info": ("#06b6d4", "rgba(6,182,212,0.12)"),
            }
            pills = []
            for s in today_signals[:18]:
                border, bg = sig_colors.get(s["severity"], ("#94a3b8", "rgba(148,163,184,0.12)"))
                pills.append(
                    f'<span style="display:inline-flex;align-items:center;gap:0.35rem;'
                    f'padding:0.24rem 0.65rem;border-radius:999px;font-size:0.76rem;'
                    f'border:1px solid {border};background:{bg};">'
                    f'<strong>{s["kind"]}</strong> {s["code"]} {s["name"]} ({s["detail"]})</span>'
                )
            st.markdown(
                f'<div style="display:flex;flex-wrap:wrap;gap:0.4rem;">{"".join(pills)}</div>',
                unsafe_allow_html=True,
            )
            if len(today_signals) > 18:
                st.caption(f"※ 他 {len(today_signals) - 18} 件のシグナルがあります。")

    search_query = st.text_input(
        "銘柄コード・銘柄名で検索",
        placeholder="例: 8031, 三井物産, 141A",
    ).strip()

    display_df = filtered_df.copy()
    if search_query:
        q = search_query.lower()
        display_df = display_df[
            display_df["code"].str.lower().str.contains(q, na=False)
            | display_df["name"].str.lower().str.contains(q, na=False)
        ]

    display_cols = [c for c in DISPLAY_COL_LABELS if c in display_df.columns]
    favs = get_favorites()
    table_df = display_df[display_cols].rename(columns=DISPLAY_COL_LABELS).reset_index(drop=True)
    visible_codes = display_df["code"].reset_index(drop=True)
    table_df.insert(0, "★", visible_codes.isin(favs))

    st.caption("表の左端「★」にチェックを入れると、その場で**お気に入り登録・解除**ができます。")
    readonly_cols = [c for c in table_df.columns if c != "★"]
    edited_df = st.data_editor(
        table_df,
        use_container_width=True,
        hide_index=True,
        disabled=readonly_cols,
        key="list_fav_editor",
        column_config={
            "★": st.column_config.CheckboxColumn("★", help="お気に入り登録", default=False, width="small"),
            "終値(円)": st.column_config.NumberColumn(format="%,.1f"),
            "出来高": st.column_config.NumberColumn(format="%,d"),
            "前日比(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "PER(倍)": st.column_config.NumberColumn(format="%.2f"),
            "PBR(倍)": st.column_config.NumberColumn(format="%.2f"),
            "配当利回り(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "配当性向(%)": st.column_config.NumberColumn(format="%.1f%%"),
            "時価総額(億円)": st.column_config.NumberColumn(format="%,.1f"),
            "ROE(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "25日乖離率(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "75日乖離率(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "RSI(14)": st.column_config.NumberColumn(format="%.1f"),
            "出来高倍率(25日)": st.column_config.NumberColumn(format="%.2fx"),
            "52週高値比(%)": st.column_config.NumberColumn(format="%+.1f%%"),
            "52週安値比(%)": st.column_config.NumberColumn(format="%+.1f%%"),
            "次回決算日": st.column_config.TextColumn(),
        },
    )

    visible_code_set = set(visible_codes.tolist())
    current_visible_favs = favs & visible_code_set
    edited_fav_mask = edited_df["★"].fillna(False).astype(bool)
    new_visible_favs = set(edited_df.loc[edited_fav_mask, "コード"].astype(str).str.upper().tolist())

    if new_visible_favs != current_visible_favs:
        updated_favs = (favs - visible_code_set) | new_visible_favs
        save_favorites(updated_favs)
        st.rerun()

    export_df = edited_df.copy()
    export_df["★"] = export_df["★"].map(lambda x: "★" if x else "")
    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="絞り込み結果をCSVダウンロード",
        data=csv_bytes,
        file_name=f"filtered_stocks_{latest_date}.csv",
        mime="text/csv",
    )


def render_compare_tab(snapshot_df: pd.DataFrame, history_df: pd.DataFrame) -> None:
    """【比較】タブ（複数銘柄の株価・指標を並べて比較）を描画する。"""
    if snapshot_df.empty or history_df.empty:
        st.info("比較できるデータがまだありません。")
        return

    favs = get_favorites()
    sorted_snap = snapshot_df.sort_values("code").copy()
    code_to_label = {
        row["code"]: (
            f"{'★ ' if row['code'] in favs else ''}{row['code']} - {row['name']}"
            if row["name"]
            else f"{'★ ' if row['code'] in favs else ''}{row['code']}"
        )
        for _, row in sorted_snap.iterrows()
    }
    label_to_code = {v: k for k, v in code_to_label.items()}
    all_labels = list(code_to_label.values())

    # デフォルト選択：お気に入りがあればお気に入り、なければ代表的な上位4銘柄
    if favs:
        default_codes = [c for c in sorted(favs) if c in code_to_label][:6]
    else:
        preferred = ["8031", "8058", "8306", "7203"]
        default_codes = [c for c in preferred if c in code_to_label]
        if len(default_codes) < 2:
            default_codes = sorted_snap["code"].head(4).tolist()
    default_labels = [code_to_label[c] for c in default_codes]

    c_sel, c_period, c_mode = st.columns([3, 1, 2])
    with c_sel:
        selected_labels = st.multiselect(
            "比較する銘柄を選択（複数可）",
            options=all_labels,
            default=default_labels,
            placeholder="銘柄を選んで並べて比較...",
        )
    with c_period:
        period_choice = st.selectbox("表示期間", options=["全期間", "3ヶ月", "1ヶ月"], index=0)
    with c_mode:
        chart_mode = st.radio(
            "縦軸の表示",
            options=["基準日 = 100（騰落率比較）", "株価（円）"],
            horizontal=True,
        )

    selected_codes = [label_to_code[lbl] for lbl in selected_labels]
    if not selected_codes:
        st.info("上のボックスから比較したい銘柄を1つ以上選択してください。")
        return

    comp_hist = history_df[history_df["code"].isin(selected_codes)].copy()
    comp_hist["date_dt"] = pd.to_datetime(comp_hist["date"], errors="coerce")
    comp_hist = comp_hist.dropna(subset=["date_dt", "close"]).sort_values(["code", "date_dt"])

    if period_choice != "全期間" and not comp_hist.empty:
        days = 90 if period_choice == "3ヶ月" else 30
        cutoff = comp_hist["date_dt"].max() - pd.Timedelta(days=days)
        comp_hist = comp_hist[comp_hist["date_dt"] >= cutoff]

    if comp_hist.empty:
        st.warning("選択した期間に比較可能なデータがありません。")
        return

    # 基準日=100 の指数化と期間騰落率の計算
    period_returns: dict[str, float] = {}
    comp_hist["display_label"] = comp_hist["code"] + " " + comp_hist["name"].fillna("")
    normalized_frames = []
    for code, grp in comp_hist.groupby("code"):
        grp = grp.sort_values("date_dt").copy()
        base_close = float(grp["close"].iloc[0])
        last_close = float(grp["close"].iloc[-1])
        if base_close > 0:
            grp["normalized"] = (grp["close"] / base_close) * 100.0
            period_returns[code] = round(((last_close - base_close) / base_close) * 100.0, 2)
        else:
            grp["normalized"] = pd.NA
            period_returns[code] = float("nan")
        normalized_frames.append(grp)
    plot_df = pd.concat(normalized_frames, ignore_index=True)

    y_col = "normalized" if chart_mode.startswith("基準日") else "close"
    y_title = "相対パフォーマンス（開始日=100）" if y_col == "normalized" else "終値（円）"

    st.subheader("株価推移の比較")
    fig_cmp = px.line(
        plot_df,
        x="date",
        y=y_col,
        color="display_label",
        labels={"date": "日付", y_col: y_title, "display_label": "銘柄"},
    )
    if y_col == "normalized":
        fig_cmp.add_hline(y=100, line_dash="dot", line_color="gray")
    fig_cmp.update_layout(
        height=420,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    st.subheader("指標の横並び比較")
    comp_snap = snapshot_df[snapshot_df["code"].isin(selected_codes)].copy()
    comp_snap["期間騰落率(%)"] = comp_snap["code"].map(period_returns)
    comp_snap["★"] = comp_snap["code"].map(lambda c: "★" if c in favs else "")

    cols_order = [
        "★",
        "code",
        "name",
        "sector",
        "close",
        "change_pct",
        "期間騰落率(%)",
        "per",
        "pbr",
        "dividend_yield_pct",
        "roe_pct",
        "rsi14",
        "ma25_dev_pct",
        "ma75_dev_pct",
        "volume_ratio_25d",
        "market_cap_oku",
    ]
    cols_present = [c for c in cols_order if c in comp_snap.columns]
    cmp_table = comp_snap[cols_present].rename(columns=DISPLAY_COL_LABELS)

    st.dataframe(
        cmp_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "★": st.column_config.TextColumn(width="small"),
            "終値(円)": st.column_config.NumberColumn(format="%,.1f"),
            "前日比(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "期間騰落率(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "PER(倍)": st.column_config.NumberColumn(format="%.2f"),
            "PBR(倍)": st.column_config.NumberColumn(format="%.2f"),
            "配当利回り(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "ROE(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "RSI(14)": st.column_config.NumberColumn(format="%.1f"),
            "25日乖離率(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "75日乖離率(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "出来高倍率(25日)": st.column_config.NumberColumn(format="%.2fx"),
            "時価総額(億円)": st.column_config.NumberColumn(format="%,.1f"),
        },
    )


def render_analysis_tab(
    filtered_df: pd.DataFrame, history_df: pd.DataFrame, filters: dict
) -> None:
    """【分析】タブ（散布図・条件合致銘柄数の日次推移）を描画する。"""
    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        show_labels = st.toggle(
            "銘柄コードラベルを表示",
            value=False,
            help="銘柄数が多いと文字が重なるため、通常はOFFにしてホバーで確認するのが見やすいです。",
        )
    with ctrl2:
        exclude_per_outlier = st.toggle(
            "PER 外れ値（60倍超）を除外",
            value=True,
            help="PERが極端に高い銘柄によって他の銘柄が左端に寄るのを防ぎ、見やすく拡大表示します。",
        )
    with ctrl3:
        show_legend = st.toggle(
            "業種別の凡例を表示",
            value=False,
            help="ONにするとグラフの下に業種の色一覧を表示します（ホバーでも業種を確認できます）。",
        )

    legend_cfg = dict(
        orientation="h",
        yanchor="top",
        y=-0.16,
        xanchor="left",
        x=0,
        title_text="",
        font=dict(size=11),
    )

    st.subheader("PER vs PBR 散布図")
    per_pbr_df = filtered_df.dropna(subset=["per", "pbr"]).copy()
    outlier_note = ""
    if exclude_per_outlier and not per_pbr_df.empty:
        outliers = per_pbr_df[per_pbr_df["per"] > 60]
        if not outliers.empty:
            outlier_list = ", ".join(
                f"{r['code']}({r['per']:.0f}倍)" for _, r in outliers.iterrows()
            )
            outlier_note = f"※ 拡大表示のため PER 60倍超を除外中: {outlier_list}"
            per_pbr_df = per_pbr_df[per_pbr_df["per"] <= 60]

    if per_pbr_df.empty:
        st.info("PER・PBR の両方が揃っている合致銘柄がありません。")
    else:
        fig_val = px.scatter(
            per_pbr_df,
            x="per",
            y="pbr",
            color="sector",
            hover_name="name",
            hover_data={
                "code": True,
                "sector": True,
                "per": ":.2f",
                "pbr": ":.2f",
                "dividend_yield_pct": ":.2f",
                "roe_pct": ":.2f",
            },
            labels={
                "per": "PER（倍）",
                "pbr": "PBR（倍）",
                "sector": "業種",
                "code": "コード",
                "dividend_yield_pct": "配当利回り(%)",
                "roe_pct": "ROE(%)",
            },
            text="code" if show_labels else None,
        )
        fig_val.add_hline(
            y=1.0,
            line_dash="dot",
            line_color="#22c55e",
            annotation_text="PBR 1.0倍",
            annotation_position="top right",
        )
        fig_val.add_vline(
            x=15.0,
            line_dash="dot",
            line_color="rgba(148,163,184,0.65)",
            annotation_text="PER 15倍",
            annotation_position="top left",
        )
        fig_val.update_traces(
            marker=dict(size=12, opacity=0.88, line=dict(width=0.9, color="rgba(255,255,255,0.5)")),
            textposition="top center",
        )
        fig_val.update_layout(
            height=460,
            showlegend=show_legend,
            legend=legend_cfg,
            margin=dict(l=20, r=20, t=24, b=80 if show_legend else 24),
        )
        st.plotly_chart(fig_val, use_container_width=True)
        if outlier_note:
            st.caption(outlier_note)

    st.divider()
    st.subheader("25日移動平均乖離率 vs RSI(14)")
    tech_df = filtered_df.dropna(subset=["ma25_dev_pct", "rsi14"]).copy()
    if tech_df.empty:
        st.info("25日乖離率・RSI(14) の両方が揃っている合致銘柄がありません。")
    else:
        fig_tech = px.scatter(
            tech_df,
            x="ma25_dev_pct",
            y="rsi14",
            color="sector",
            hover_name="name",
            hover_data={
                "code": True,
                "sector": True,
                "ma25_dev_pct": ":.2f",
                "ma75_dev_pct": ":.2f",
                "rsi14": ":.1f",
                "change_pct": ":.2f",
            },
            labels={
                "ma25_dev_pct": "25日移動平均乖離率（%）",
                "rsi14": "RSI(14)",
                "sector": "業種",
                "code": "コード",
                "ma75_dev_pct": "75日乖離率(%)",
                "change_pct": "前日比(%)",
            },
            text="code" if show_labels else None,
        )
        fig_tech.add_hline(y=70, line_dash="dash", line_color="#ef4444", annotation_text="買われすぎ (70)")
        fig_tech.add_hline(y=30, line_dash="dash", line_color="#22c55e", annotation_text="売られすぎ (30)")
        fig_tech.add_vline(x=0, line_dash="dot", line_color="rgba(148,163,184,0.65)")
        fig_tech.update_traces(
            marker=dict(size=12, opacity=0.88, line=dict(width=0.9, color="rgba(255,255,255,0.5)")),
            textposition="top center",
        )
        fig_tech.update_layout(
            height=460,
            showlegend=show_legend,
            legend=legend_cfg,
            margin=dict(l=20, r=20, t=24, b=80 if show_legend else 24),
        )
        st.plotly_chart(fig_tech, use_container_width=True)

    st.divider()
    st.subheader("条件合致銘柄数の日次推移")
    if history_df.empty:
        st.info("履歴データがまだありません。")
    else:
        hist_filtered = apply_filters(history_df, filters)
        all_dates = pd.DataFrame({"date": sorted(history_df["date"].dropna().unique())})
        daily_counts = (
            hist_filtered.groupby("date")["code"].nunique().reset_index(name="合致銘柄数")
        )
        trend_df = all_dates.merge(daily_counts, on="date", how="left").fillna({"合致銘柄数": 0})
        trend_df["合致銘柄数"] = trend_df["合致銘柄数"].astype(int)

        fig_trend = px.line(
            trend_df,
            x="date",
            y="合致銘柄数",
            markers=True,
            labels={"date": "営業日", "合致銘柄数": "条件合致銘柄数"},
        )
        max_count = max(int(trend_df["合致銘柄数"].max()), 1)
        fig_trend.update_yaxes(dtick=1, tickformat="d", range=[0, max_count + 1])
        fig_trend.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_trend, use_container_width=True)
        st.caption(
            "※ 初回バックフィル分（過去日）は株価・テクニカル指標のみ保存されているため、"
            "ファンダメンタル指標で絞り込みかつ欠損値除外（トグルOFF）にした場合は、財務指標が記録された日のみ集計されます。"
        )

    # セクター（業種）別の強弱ランキング & セクター分散グラフ
    st.divider()
    sec_left, sec_right = st.columns([3, 2])
    with sec_left:
        st.subheader("業種（セクター）別の強弱ランキング")
        sector_perf = calc_sector_performance(history_df)
        if sector_perf.empty:
            st.info("業種別の集計データがまだありません。")
        else:
            rank_period = st.radio(
                "集計期間", options=["騰落1ヶ月", "騰落1週間", "騰落1日"], horizontal=True
            )
            perf_sorted = sector_perf.sort_values(rank_period, ascending=True).copy()
            fig_sec = px.bar(
                perf_sorted,
                x=rank_period,
                y="sector",
                orientation="h",
                color=rank_period,
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
                labels={rank_period: f"平均{rank_period}(%)", "sector": "業種"},
                text=rank_period,
            )
            fig_sec.update_traces(texttemplate="%{text:+.2f}%", textposition="outside")
            fig_sec.update_layout(
                height=max(360, len(perf_sorted) * 24),
                coloraxis_showscale=False,
                margin=dict(l=10, r=40, t=20, b=20),
            )
            st.plotly_chart(fig_sec, use_container_width=True)

            st.dataframe(
                sector_perf.rename(columns={"sector": "業種"}),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "騰落1日": st.column_config.NumberColumn(format="%+.2f%%"),
                    "騰落1週間": st.column_config.NumberColumn(format="%+.2f%%"),
                    "騰落1ヶ月": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )

    with sec_right:
        st.subheader("セクター分散グラフ")
        dist_scope = st.radio(
            "対象",
            options=["全監視銘柄", "お気に入り（★）", "保有中（株数登録済み）"],
            horizontal=True,
        )
        dist_df = filtered_df.copy()
        if dist_scope == "お気に入り（★）":
            dist_df = history_df[["code", "sector"]].drop_duplicates("code")
            dist_df = dist_df[dist_df["code"].isin(get_favorites())]
        elif dist_scope == "保有中（株数登録済み）":
            plan_df = get_trade_plans()
            held_codes = set(
                plan_df.loc[pd.to_numeric(plan_df["shares"], errors="coerce").fillna(0) > 0, "code"]
                .astype(str)
                .tolist()
            )
            dist_df = history_df[["code", "sector"]].drop_duplicates("code")
            dist_df = dist_df[dist_df["code"].isin(held_codes)]

        if dist_df.empty:
            st.info(f"「{dist_scope}」に該当する銘柄がありません。")
        else:
            sec_counts = (
                dist_df.assign(sector=dist_df["sector"].fillna("未分類").replace("", "未分類"))
                .groupby("sector", as_index=False)["code"]
                .nunique()
                .rename(columns={"sector": "業種", "code": "銘柄数"})
            )
            fig_pie = px.pie(
                sec_counts,
                names="業種",
                values="銘柄数",
                hole=0.5,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(
                height=390,
                showlegend=False,
                margin=dict(l=10, r=10, t=20, b=20),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            st.caption(f"対象: {len(dist_df)} 銘柄 / {len(sec_counts)} 業種")


def render_detail_tab(snapshot_df: pd.DataFrame, history_df: pd.DataFrame) -> None:
    """【個別詳細】タブを描画する。"""
    if history_df.empty:
        st.info("履歴データがまだありません。")
        return

    code_name_df = (
        snapshot_df[["code", "name"]].drop_duplicates("code").sort_values("code")
        if not snapshot_df.empty
        else history_df[["code", "name"]].drop_duplicates("code").sort_values("code")
    )
    options = [
        f"{row['code']} - {row['name']}" if row["name"] else row["code"]
        for _, row in code_name_df.iterrows()
    ]
    selected_label = st.selectbox("銘柄を選択", options=options)
    selected_code = selected_label.split(" - ", 1)[0]

    stock_hist = history_df[history_df["code"] == selected_code].sort_values("date").copy()
    if stock_hist.empty:
        st.warning("選択した銘柄の履歴データが見つかりません。")
        return

    latest = stock_hist.iloc[-1]

    head_col, fav_col = st.columns([4, 1])
    with head_col:
        fav_prefix = "★ " if selected_code in get_favorites() else ""
        st.markdown(
            f"### {fav_prefix}{latest['code']} {latest['name']}（{latest.get('sector') or '業種未設定'}）"
        )
    with fav_col:
        is_fav = selected_code in get_favorites()
        btn_label = "★ お気に入り解除" if is_fav else "☆ お気に入りに追加"
        if st.button(btn_label, key=f"fav_btn_{selected_code}", use_container_width=True):
            toggle_favorite(selected_code)
            st.rerun()
    wl_df = load_watchlist_df()
    note_matches = wl_df.loc[wl_df["code"] == selected_code, "note"]
    stock_note = note_matches.iloc[0] if not note_matches.empty and note_matches.iloc[0] else ""
    caption_text = f"最新基準日: {latest['date']} / 最終取得: {latest.get('fetched_at', '—')}"
    if stock_note:
        caption_text += f" / メモ: {stock_note}"
    st.caption(caption_text)

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric(
        "終値（円）",
        fmt_metric(latest["close"], "", decimals=1, comma=True),
        delta=fmt_metric(latest["change_pct"], "%", decimals=2) if pd.notna(latest["change_pct"]) else None,
    )
    r1c2.metric("出来高（株）", fmt_metric(latest["volume"], "", decimals=0, comma=True))
    r1c3.metric("時価総額（億円）", fmt_metric(latest.get("market_cap_oku"), "", decimals=1, comma=True))
    r1c4.metric("出来高倍率（25日）", fmt_metric(latest.get("volume_ratio_25d"), "x", decimals=2))

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("PER（倍）", fmt_metric(latest["per"], "", decimals=2))
    r2c2.metric("PBR（倍）", fmt_metric(latest["pbr"], "", decimals=2))
    r2c3.metric("配当利回り（%）", fmt_metric(latest["dividend_yield_pct"], "%", decimals=2))
    r2c4.metric("ROE（%）", fmt_metric(latest["roe_pct"], "%", decimals=2))

    r3c1, r3c2, r3c3, r3c4 = st.columns(4)
    r3c1.metric("RSI(14)", fmt_metric(latest["rsi14"], "", decimals=1))
    r3c2.metric("25日乖離率（%）", fmt_metric(latest.get("ma25_dev_pct"), "%", decimals=2))
    r3c3.metric("75日乖離率（%）", fmt_metric(latest.get("ma75_dev_pct"), "%", decimals=2))
    r3c4.metric("配当性向（%）", fmt_metric(latest.get("payout_ratio_pct"), "%", decimals=1))

    r4c1, r4c2, r4c3 = st.columns(3)
    r4c1.metric("52週高値比（%）", fmt_metric(latest.get("high_52w_dist_pct"), "%", decimals=1))
    r4c2.metric("52週安値比（%）", fmt_metric(latest.get("low_52w_dist_pct"), "%", decimals=1))
    earn_date = str(latest.get("next_earnings_date") or "").strip()
    days_left = calc_days_until_earnings(earn_date)
    earn_label = f"{earn_date} (あと{days_left}日)" if days_left is not None else (earn_date or "—")
    r4c3.metric("次回決算予定日", earn_label)
    if days_left is not None and days_left <= 14:
        st.warning(f"決算発表まであと **{days_left}日**（{earn_date}）です。決算またぎの急変動リスクにご注意ください。")

    # 1. 株価 + 移動平均線
    st.subheader("株価・移動平均線（25日 / 75日）")
    fig_price = go.Figure()
    fig_price.add_trace(
        go.Scatter(x=stock_hist["date"], y=stock_hist["close"], mode="lines", name="終値", line=dict(width=2.5))
    )
    if stock_hist["ma25"].notna().any():
        fig_price.add_trace(
            go.Scatter(x=stock_hist["date"], y=stock_hist["ma25"], mode="lines", name="25日移動平均", line=dict(width=1.5, dash="dash"))
        )
    if stock_hist["ma75"].notna().any():
        fig_price.add_trace(
            go.Scatter(x=stock_hist["date"], y=stock_hist["ma75"], mode="lines", name="75日移動平均", line=dict(width=1.5, dash="dot"))
        )
    fig_price.update_layout(
        height=380,
        xaxis_title="日付",
        yaxis_title="株価（円）",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_price, use_container_width=True)

    # 2. 出来高 & RSI(14)
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("出来高推移")
        fig_vol = px.bar(
            stock_hist,
            x="date",
            y="volume",
            labels={"date": "日付", "volume": "出来高（株）"},
        )
        fig_vol.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_vol, use_container_width=True)

    with c_right:
        st.subheader("RSI(14) 推移")
        rsi_df = stock_hist.dropna(subset=["rsi14"])
        if rsi_df.empty:
            st.info("RSI(14) のデータがまだ十分に蓄積されていません。")
        else:
            fig_rsi = px.line(
                rsi_df,
                x="date",
                y="rsi14",
                labels={"date": "日付", "rsi14": "RSI(14)"},
            )
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
            fig_rsi.update_yaxes(range=[0, 100])
            fig_rsi.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig_rsi, use_container_width=True)

    # 3. 財務指標（PER / PBR）の履歴推移
    fund_hist = stock_hist.dropna(subset=["per", "pbr"], how="all")
    if len(fund_hist) >= 2:
        st.subheader("PER / PBR の履歴推移")
        fig_fund = go.Figure()
        if fund_hist["per"].notna().any():
            fig_fund.add_trace(
                go.Scatter(x=fund_hist["date"], y=fund_hist["per"], mode="lines+markers", name="PER(倍)")
            )
        if fund_hist["pbr"].notna().any():
            fig_fund.add_trace(
                go.Scatter(x=fund_hist["date"], y=fund_hist["pbr"], mode="lines+markers", name="PBR(倍)")
            )
        fig_fund.update_layout(
            height=280, xaxis_title="日付", hovermode="x unified", margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_fund, use_container_width=True)
    else:
        st.caption("PER・PBR の履歴グラフは、日次データが2営業日以上蓄積されると表示されます。")


def load_watchlist_df() -> pd.DataFrame:
    """watchlist.csv を文字列型のまま読み込む。"""
    if not WATCHLIST_PATH.exists() or WATCHLIST_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=WATCHLIST_COLUMNS)

    df = pd.read_csv(
        WATCHLIST_PATH,
        dtype={"code": str, "name": str, "sector": str, "note": str},
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    for col in WATCHLIST_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].astype(str).str.strip()
    df["code"] = df["code"].str.upper()
    df = df[df["code"] != ""].reset_index(drop=True)
    return df[WATCHLIST_COLUMNS]


def save_watchlist_df(df: pd.DataFrame) -> None:
    """watchlist.csv を UTF-8 BOM でアトミック保存する。"""
    atomic_write_csv(df[WATCHLIST_COLUMNS], WATCHLIST_PATH)


def remove_code_from_data_csvs(code: str) -> None:
    """指定銘柄を stock_history.csv と latest_snapshot.csv から削除する。"""
    for path in (HISTORY_PATH, SNAPSHOT_PATH):
        if path.exists() and path.stat().st_size > 0:
            df = pd.read_csv(
                path,
                dtype={"date": str, "code": str, "name": str, "sector": str, "fetched_at": str},
                encoding="utf-8-sig",
            )
            df["code"] = df["code"].astype(str).str.strip().str.upper()
            df = df[df["code"] != code]
            atomic_write_csv(df, path)


def render_watchlist_tab() -> None:
    """【銘柄管理】タブ（お気に入り・watchlist.csv の確認・追加・削除）を描画する。"""
    # st.rerun() 後に結果メッセージを表示するためのフラッシュ処理
    flash = st.session_state.pop("watchlist_flash", None)
    if flash:
        level, message = flash
        if level == "success":
            st.success(message)
        elif level == "warning":
            st.warning(message)
        else:
            st.info(message)

    wl_df = load_watchlist_df()

    st.subheader("お気に入り銘柄の管理（★）")
    favs = get_favorites()
    if wl_df.empty:
        st.info("登録されている銘柄がありません。")
    else:
        fav_label_map = {
            row["code"]: f"{row['code']} - {row['name']}" if row["name"] else row["code"]
            for _, row in wl_df.sort_values("code").iterrows()
        }
        inv_fav_map = {v: k for k, v in fav_label_map.items()}
        current_fav_labels = [fav_label_map[c] for c in sorted(favs) if c in fav_label_map]
        with st.form("favorites_form"):
            selected_fav_labels = st.multiselect(
                "お気に入りに登録する銘柄を選択",
                options=list(fav_label_map.values()),
                default=current_fav_labels,
            )
            fav_save = st.form_submit_button("お気に入りを保存", type="primary")
        if fav_save:
            new_favs = {inv_fav_map[lbl] for lbl in selected_fav_labels}
            persisted = save_favorites(new_favs)
            msg = (
                f"お気に入りを保存しました（{len(new_favs)}銘柄）。URLと data/favorites.csv に同期済みです。"
                if persisted
                else f"お気に入りをURLに自動保存しました（{len(new_favs)}銘柄）。このURLをブックマークすると次回も復元されます。"
            )
            st.session_state["watchlist_flash"] = ("success", msg)
            st.rerun()
        if is_cloud_environment():
            st.caption("※ クラウド版はお気に入りを **URLパラメータ（`?fav=...`）に自動保存** します。更新（F5）しても消えず、URLをブックマークすればスマホ・PCどちらでもそのまま復元されます。")

    st.divider()
    st.subheader("監視銘柄リスト（data/watchlist.csv）")

    if is_cloud_environment():
        st.info(
            "Streamlit Community Cloud 上では画面からのファイル編集は無効化されています。"
            "銘柄を追加・削除する場合は、GitHub リポジトリ上で `data/watchlist.csv` を編集してコミットしてください。"
        )
    else:
        add_col, del_col = st.columns(2)

        with add_col:
            st.markdown("#### 銘柄を追加")
            with st.form("add_stock_form", clear_on_submit=True):
                raw_code = st.text_input("銘柄コード（必須）", placeholder="例: 9101 または 141A")
                new_name = st.text_input("銘柄名（任意・空欄ならYahooから自動取得）", placeholder="例: 日本郵船")
                new_sector = st.text_input("業種（任意）", placeholder="例: 海運業")
                new_note = st.text_input("メモ（任意）", placeholder="例: 高配当チェック")
                fetch_now = st.checkbox("追加と同時に過去6ヶ月分のデータを今すぐ取得する", value=True)
                submitted = st.form_submit_button("監視リストに追加", type="primary", use_container_width=True)

            if submitted:
                code = raw_code.strip().upper()
                if code.endswith(".T"):
                    code = code[:-2]

                if not code:
                    st.error("銘柄コードを入力してください。")
                elif code in set(wl_df["code"].tolist()):
                    st.warning(f"銘柄コード `{code}` はすでに登録されています。")
                else:
                    new_row = pd.DataFrame(
                        [
                            {
                                "code": code,
                                "name": new_name.strip(),
                                "sector": new_sector.strip(),
                                "note": new_note.strip(),
                            }
                        ]
                    )
                    updated_wl = pd.concat([wl_df, new_row], ignore_index=True)
                    save_watchlist_df(updated_wl)

                    if fetch_now:
                        with st.spinner(f"{code} のデータを取得中..."):
                            try:
                                fetched_at = datetime.now(JST).isoformat(timespec="seconds")
                                records = fetch_single_ticker(
                                    code=code,
                                    display_name=new_name.strip(),
                                    sector=new_sector.strip(),
                                    backfill=True,
                                    backfill_days=DEFAULT_BACKFILL_DAYS,
                                    fetched_at=fetched_at,
                                )
                                upsert_history_and_snapshot(records)
                                st.cache_data.clear()
                                st.session_state["watchlist_flash"] = (
                                    "success",
                                    f"`{code}` を追加し、{len(records)}件のデータを反映しました。",
                                )
                                st.rerun()
                            except Exception as err:
                                st.session_state["watchlist_flash"] = (
                                    "warning",
                                    f"`{code}` は監視リストに追加しましたが、即時データ取得に失敗しました: {err}",
                                )
                                st.rerun()
                    else:
                        st.session_state["watchlist_flash"] = (
                            "success",
                            f"`{code}` を監視リストに追加しました。次回データ更新時に反映されます。",
                        )
                        st.rerun()

        with del_col:
            st.markdown("#### 銘柄を削除")
            if wl_df.empty:
                st.info("登録されている銘柄がありません。")
            else:
                del_options = [
                    f"{row['code']} - {row['name']}" if row["name"] else row["code"]
                    for _, row in wl_df.iterrows()
                ]
                with st.form("delete_stock_form"):
                    target_label = st.selectbox("削除する銘柄", options=del_options)
                    also_remove_data = st.checkbox(
                        "一覧・履歴CSVからもこの銘柄のデータを削除する",
                        value=False,
                    )
                    del_submitted = st.form_submit_button("選択した銘柄を削除", use_container_width=True)

                if del_submitted:
                    target_code = target_label.split(" - ", 1)[0]
                    updated_wl = wl_df[wl_df["code"] != target_code].reset_index(drop=True)
                    save_watchlist_df(updated_wl)
                    if also_remove_data:
                        remove_code_from_data_csvs(target_code)
                        st.cache_data.clear()
                    st.session_state["watchlist_flash"] = (
                        "success",
                        f"`{target_code}` を監視リストから削除しました。",
                    )
                    st.rerun()

    st.divider()
    st.markdown(f"#### 現在の登録銘柄（{len(wl_df)} 銘柄）")
    st.dataframe(
        wl_df.rename(columns={"code": "コード", "name": "銘柄名", "sector": "業種", "note": "メモ"}),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# メインエントリーポイント
# ---------------------------------------------------------------------------
def render_header(snapshot_df: pd.DataFrame) -> None:
    """モダンでコンパクトなトップヘッダーを描画する。"""
    latest_date = (
        snapshot_df["date"].max()
        if not snapshot_df.empty and "date" in snapshot_df.columns
        else "—"
    )
    count_label = f"{len(snapshot_df)} 銘柄" if not snapshot_df.empty else "未取得"

    st.markdown(
        f"""
        <style>
          .block-container {{
            padding-top: 4rem;
            padding-bottom: 2rem;
          }}
          [data-testid="stMetric"] {{
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
          }}
          [data-testid="stMetricLabel"] {{
            font-size: 0.75rem !important;
            opacity: 0.75;
          }}
          [data-testid="stMetricValue"] {{
            font-size: 1.38rem !important;
            font-weight: 600 !important;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: visible !important;
            text-overflow: clip !important;
          }}
          [data-testid="stMetricDelta"] {{
            font-size: 0.78rem !important;
          }}
          .app-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding: 0 0 0.85rem 0;
            margin-bottom: 0.9rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.22);
          }}
          .app-header-left {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
          }}
          .app-logo {{
            width: 30px;
            height: 30px;
            border-radius: 8px;
            background: linear-gradient(135deg, #2563eb 0%, #06b6d4 100%);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 2px 10px rgba(37, 99, 235, 0.28);
            flex-shrink: 0;
          }}
          .app-title-group {{
            display: flex;
            flex-direction: column;
            line-height: 1.2;
          }}
          .app-title {{
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            margin: 0;
          }}
          .app-subtitle {{
            font-size: 0.76rem;
            opacity: 0.65;
            margin-top: 0.12rem;
          }}
          .app-badges {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
          }}
          .app-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.72rem;
            font-weight: 500;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(148, 163, 184, 0.08);
            letter-spacing: 0.01em;
            white-space: nowrap;
          }}
          .status-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: #22c55e;
            box-shadow: 0 0 6px rgba(34, 197, 94, 0.7);
          }}
        </style>
        <div class="app-header">
          <div class="app-header-left">
            <div class="app-logo" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
                   stroke="#ffffff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="22 7 13.5 15.5 8.5 10.5 2 17"></polyline>
                <polyline points="16 7 22 7 22 13"></polyline>
              </svg>
            </div>
            <div class="app-title-group">
              <div class="app-title">JP Stock Screener</div>
              <div class="app-subtitle">日本株スクリーニング・テクニカル分析</div>
            </div>
          </div>
          <div class="app-badges">
            <span class="app-badge"><span class="status-dot"></span>自動更新 平日 18:17 JST</span>
            <span class="app-badge">{count_label} · {latest_date}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_trade_plans() -> pd.DataFrame:
    """セッション状態または data/trade_plan.csv からトレードプランを取得する。"""
    if "trade_plans" not in st.session_state:
        st.session_state["trade_plans"] = load_trade_plans(TRADE_PLAN_PATH)
    return st.session_state["trade_plans"]


def persist_trade_plans(plan_df: pd.DataFrame) -> bool:
    """トレードプランを保存する。ローカル環境では data/trade_plan.csv に永続化する。"""
    normalized = normalize_plan_df(plan_df)
    st.session_state["trade_plans"] = normalized
    if is_cloud_environment():
        return False
    save_trade_plans(normalized, TRADE_PLAN_PATH)
    return True


def _get_risk_rules() -> tuple[float, float]:
    """個人のデフォルト損切(%)・利確(%)ルールをURLパラメータまたはセッションから取得する。"""
    if "default_sl_pct" not in st.session_state:
        raw_sl = st.query_params.get("sl", "8.0")
        try:
            st.session_state["default_sl_pct"] = max(0.5, min(50.0, float(raw_sl)))
        except (TypeError, ValueError):
            st.session_state["default_sl_pct"] = 8.0
    if "default_tp_pct" not in st.session_state:
        raw_tp = st.query_params.get("tp", "15.0")
        try:
            st.session_state["default_tp_pct"] = max(0.5, min(200.0, float(raw_tp)))
        except (TypeError, ValueError):
            st.session_state["default_tp_pct"] = 15.0
    return float(st.session_state["default_sl_pct"]), float(st.session_state["default_tp_pct"])


def _apply_auto_pct_lines(df: pd.DataFrame, sl_pct: float, tp_pct: float, base_col: str) -> pd.DataFrame:
    """未設定の損切ライン・利確目安を個人の%ルールから自動計算して補完する。"""
    out = df.copy()
    for idx, row in out.iterrows():
        base = row.get(base_col)
        if pd.isna(base) or float(base) <= 0:
            base = row.get("close")
        if pd.isna(base) or float(base) <= 0:
            continue
        base_f = float(base)
        if pd.isna(row.get("stop_loss")):
            out.at[idx, "stop_loss"] = round(base_f * (1.0 - sl_pct / 100.0), 1)
        if pd.isna(row.get("target_price")):
            out.at[idx, "target_price"] = round(base_f * (1.0 + tp_pct / 100.0), 1)
    return out


def render_plan_tab(snapshot_df: pd.DataFrame, history_df: pd.DataFrame) -> None:
    """【監視プラン】タブ（%ルール自動計算・監視銘柄／保有銘柄の分離管理）を描画する。"""
    flash = st.session_state.pop("plan_flash", None)
    if flash:
        level, msg = flash
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    # 個人リスクルール設定バー（URLにも自動同期）
    cur_sl, cur_tp = _get_risk_rules()
    with st.container(border=True):
        rc1, rc2, rc3, rc4 = st.columns([1.6, 1.6, 1.8, 2.2])
        with rc1:
            sl_pct = st.number_input(
                "自分の損切ルール（%）",
                min_value=0.5,
                max_value=50.0,
                value=cur_sl,
                step=0.5,
                format="%.1f",
                help="未入力の銘柄に対して、基準価格からこの％下で損切ラインを自動表示します。",
            )
        with rc2:
            tp_pct = st.number_input(
                "自分の利確ルール（%）",
                min_value=0.5,
                max_value=200.0,
                value=cur_tp,
                step=0.5,
                format="%.1f",
                help="未入力の銘柄に対して、基準価格からこの％上で利確目安を自動表示します。",
            )
        with rc3:
            auto_apply = st.toggle(
                "％ルールで自動表示",
                value=True,
                help="ONにすると、損切・利確が未設定の銘柄にも％ルールから算出した価格を自動表示・判定します。",
            )
        with rc4:
            st.caption(
                f"自動計算ルール: **損切 -{sl_pct:.1f}% / 利確 +{tp_pct:.1f}%**  \n"
                "（手動入力した価格がある銘柄は手動値を優先）"
            )

    if sl_pct != cur_sl or tp_pct != cur_tp:
        st.session_state["default_sl_pct"] = sl_pct
        st.session_state["default_tp_pct"] = tp_pct
        st.query_params["sl"] = f"{sl_pct:.1f}"
        st.query_params["tp"] = f"{tp_pct:.1f}"

    wl_df = load_watchlist_df()
    plan_df = get_trade_plans()
    view_df = build_plan_view_df(wl_df, snapshot_df, plan_df)

    # 監視銘柄と保有銘柄を分離
    is_held_mask = (view_df["status"] == "保有中") | (
        pd.to_numeric(view_df["shares"], errors="coerce").fillna(0) > 0
    )

    if auto_apply:
        watch_base = _apply_auto_pct_lines(view_df[~is_held_mask].copy(), sl_pct, tp_pct, "entry_price")
        held_base = _apply_auto_pct_lines(view_df[is_held_mask].copy(), sl_pct, tp_pct, "avg_cost")
        # 自動補完後の価格で距離(%)・RR比・判定を再計算
        for sub_df in (watch_base, held_base):
            if not sub_df.empty:
                from src.plan_store import calc_distance_pct, calc_risk_reward, classify_signal
                for idx, r in sub_df.iterrows():
                    sig = classify_signal(r.get("close"), r.get("entry_price"), r.get("stop_loss"), r.get("target_price"), str(r.get("status", "監視中")))
                    sub_df.at[idx, "signal"] = sig.label
                    sub_df.at[idx, "signal_severity"] = sig.severity
                    sub_df.at[idx, "entry_dist_pct"] = calc_distance_pct(r.get("close"), r.get("entry_price"))
                    sub_df.at[idx, "stop_dist_pct"] = calc_distance_pct(r.get("close"), r.get("stop_loss"))
                    sub_df.at[idx, "target_dist_pct"] = calc_distance_pct(r.get("close"), r.get("target_price"))
                    sub_df.at[idx, "rr_ratio"] = calc_risk_reward(r.get("entry_price"), r.get("stop_loss"), r.get("target_price"))
        combined_view = pd.concat([watch_base, held_base], ignore_index=True).sort_values("code").reset_index(drop=True)
    else:
        watch_base = view_df[~is_held_mask].copy()
        held_base = view_df[is_held_mask].copy()
        combined_view = view_df.copy()

    configured_mask = (
        combined_view["entry_price"].notna()
        | combined_view["stop_loss"].notna()
        | combined_view["target_price"].notna()
        | (combined_view["memo"].astype(str).str.strip() != "")
        | (combined_view["status"] != "監視中")
        | (pd.to_numeric(combined_view["shares"], errors="coerce").fillna(0) > 0)
    )
    configured_df = combined_view[configured_mask]

    # 全体KPIサマリー
    buy_ready_count = int(watch_base["signal"].isin(["買いゾーン", "買付接近"]).sum()) if not watch_base.empty else 0
    stop_hit_count = int((combined_view["signal"] == "損切到達").sum()) if not combined_view.empty else 0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("監視銘柄", f"{len(watch_base)} 銘柄")
    k2.metric("保有銘柄", f"{len(held_base)} 銘柄")
    k3.metric("買いゾーン / 接近", f"{buy_ready_count} 銘柄")
    k4.metric("損切ライン到達", f"{stop_hit_count} 銘柄")

    # アラートバッジ
    alert_df = combined_view[combined_view["signal"].isin(["損切到達", "買いゾーン", "買付接近", "利確圏"])].copy()
    if not alert_df.empty:
        color_map = {
            "danger": ("#ef4444", "rgba(239,68,68,0.12)"),
            "success": ("#22c55e", "rgba(34,197,94,0.12)"),
            "warning": ("#f59e0b", "rgba(245,158,11,0.12)"),
            "info": ("#06b6d4", "rgba(6,182,212,0.12)"),
        }
        pills = []
        for _, r in alert_df.head(20).iterrows():
            border, bg = color_map.get(r["signal_severity"], ("#94a3b8", "rgba(148,163,184,0.12)"))
            close_txt = f"{r['close']:,.1f}円" if pd.notna(r["close"]) else "—"
            pills.append(
                f'<span style="display:inline-flex;align-items:center;gap:0.4rem;'
                f'padding:0.26rem 0.68rem;border-radius:999px;font-size:0.76rem;font-weight:500;'
                f'border:1px solid {border};background:{bg};">'
                f'<strong>{r["signal"]}</strong> {r["code"]} {r["name"]} ({close_txt})</span>'
            )
        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;gap:0.42rem;margin:0.35rem 0 0.7rem 0;">'
            f'{"".join(pills)}</div>',
            unsafe_allow_html=True,
        )

    def _save_edited_subset(edited_sub: pd.DataFrame) -> None:
        visible_codes = set(edited_sub["code"].astype(str).str.upper().tolist())
        hidden_plans = plan_df[~plan_df["code"].isin(visible_codes)].copy()

        # 分離タブで非表示の列（例：保有側のentry_price、監視側のshares/avg_cost）を既存値から補完
        merged_input = edited_sub.copy()
        if not plan_df.empty:
            prev_idx = plan_df.set_index("code")
            for col in ("entry_price", "stop_loss", "target_price", "shares", "avg_cost", "memo"):
                if col not in merged_input.columns:
                    merged_input[col] = merged_input["code"].map(
                        lambda c, _col=col: prev_idx.at[c, _col] if c in prev_idx.index else None
                    )

        updated_visible = extract_edited_plans(merged_input, plan_df)
        merged_plans = normalize_plan_df(pd.concat([hidden_plans, updated_visible], ignore_index=True))
        warnings = validate_plan_rows(merged_plans)
        persisted = persist_trade_plans(merged_plans)
        if warnings:
            st.session_state["plan_flash"] = (
                "warning",
                "保存しましたが、以下を確認してください:\n- " + "\n- ".join(warnings),
            )
        elif persisted:
            st.session_state["plan_flash"] = (
                "success",
                f"監視プランを `data/trade_plan.csv` に保存しました（{len(merged_plans)}銘柄）。",
            )
        else:
            st.session_state["plan_flash"] = (
                "info",
                f"監視プランを反映しました（{len(merged_plans)}銘柄・クラウド版ではバックアップCSVをダウンロードして保管してください）。",
            )
        st.rerun()

    # 監視銘柄 と 保有銘柄 を別タブに分離
    sub_watch, sub_held = st.tabs([f"監視銘柄（{len(watch_base)}）", f"保有銘柄（{len(held_base)}）"])

    with sub_watch:
        wf1, wf2 = st.columns([2, 3])
        with wf1:
            watch_only_entry = st.toggle("購入目安・メモ設定済みのみ", value=False, key="watch_only_entry")
        with wf2:
            watch_search = st.text_input("コード・銘柄名で絞る", key="watch_search", placeholder="例: 8306, 三井物産").strip()

        w_show = watch_base.copy()
        if watch_only_entry:
            w_show = w_show[w_show["entry_price"].notna() | (w_show["memo"].astype(str).str.strip() != "")]
        if watch_search:
            q = watch_search.lower()
            w_show = w_show[
                w_show["code"].str.lower().str.contains(q, na=False)
                | w_show["name"].str.lower().str.contains(q, na=False)
            ]

        st.caption("ステータスを **`保有中`** に変更して保存すると、自動で「保有銘柄」タブへ移動します。")
        w_cols = [
            "code", "name", "signal", "status", "close",
            "entry_price", "stop_loss", "target_price",
            "entry_dist_pct", "stop_dist_pct", "target_dist_pct", "rr_ratio", "memo",
        ]
        w_readonly = ["code", "name", "signal", "close", "entry_dist_pct", "stop_dist_pct", "target_dist_pct", "rr_ratio"]
        w_edited = st.data_editor(
            w_show[w_cols].reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
            disabled=w_readonly,
            key="watch_plan_editor",
            column_config={
                "code": st.column_config.TextColumn("コード", width="small"),
                "name": st.column_config.TextColumn("銘柄名"),
                "signal": st.column_config.TextColumn("判定", width="small"),
                "status": st.column_config.SelectboxColumn("ステータス", options=STATUS_OPTIONS, required=True),
                "close": st.column_config.NumberColumn("現在値(円)", format="%,.1f"),
                "entry_price": st.column_config.NumberColumn("購入目安(円)", min_value=0.0, step=10.0, format="%,.1f"),
                "stop_loss": st.column_config.NumberColumn(f"損切ライン(円) [-{sl_pct:.1f}%]", min_value=0.0, step=10.0, format="%,.1f"),
                "target_price": st.column_config.NumberColumn(f"利確目安(円) [+{tp_pct:.1f}%]", min_value=0.0, step=10.0, format="%,.1f"),
                "entry_dist_pct": st.column_config.NumberColumn("買付まで(%)", format="%+.1f%%"),
                "stop_dist_pct": st.column_config.NumberColumn("損切まで(%)", format="%+.1f%%"),
                "target_dist_pct": st.column_config.NumberColumn("利確まで(%)", format="%+.1f%%"),
                "rr_ratio": st.column_config.NumberColumn("RR比", format="%.2fx"),
                "memo": st.column_config.TextColumn("戦略メモ", width="large"),
            },
        )
        if st.button("監視銘柄プランを保存", type="primary", key="save_watch_btn"):
            _save_edited_subset(w_edited)

    with sub_held:
        held_calc_df, pf = calc_portfolio_summary(held_base)
        if not held_calc_df.empty:
            pf1, pf2, pf3, pf4 = st.columns(4)
            pf1.metric("評価額合計（円）", f"{pf['total_value']:,.0f}")
            pf2.metric("評価損益（円）", f"{pf['total_pnl']:+,.0f}", delta=f"{pf['total_pnl_pct']:+.2f}%")
            pf3.metric("年間予想配当金（円）", f"{pf['total_annual_div']:,.0f}")
            pf4.metric("取得利回り（YOC）", f"{pf['portfolio_yield_on_cost']:.2f}%")

        if held_base.empty:
            st.info("まだ保有銘柄がありません。「監視銘柄」タブでステータスを「保有中」に変更して保存するか、下のクイック登録から追加してください。")
        else:
            st.caption("`保有株数`・`取得単価(円)`・`損切ライン`・`利確目安` を管理できます。`監視中` に戻して保存すると監視銘柄タブへ戻ります。")
            h_disp = held_base.copy()
            if not held_calc_df.empty:
                calc_merge = held_calc_df[["code", "pnl_yen", "pnl_pct", "yield_on_cost_pct", "annual_div_yen"]]
                h_disp = h_disp.merge(calc_merge, on="code", how="left")
            else:
                for col in ("pnl_yen", "pnl_pct", "yield_on_cost_pct", "annual_div_yen"):
                    h_disp[col] = pd.NA

            h_cols = [
                "code", "name", "signal", "status", "close",
                "shares", "avg_cost", "stop_loss", "target_price",
                "pnl_yen", "pnl_pct", "yield_on_cost_pct", "annual_div_yen", "memo",
            ]
            h_readonly = ["code", "name", "signal", "close", "pnl_yen", "pnl_pct", "yield_on_cost_pct", "annual_div_yen"]
            h_edited = st.data_editor(
                h_disp[h_cols].reset_index(drop=True),
                use_container_width=True,
                hide_index=True,
                disabled=h_readonly,
                key="held_plan_editor",
                column_config={
                    "code": st.column_config.TextColumn("コード", width="small"),
                    "name": st.column_config.TextColumn("銘柄名"),
                    "signal": st.column_config.TextColumn("判定", width="small"),
                    "status": st.column_config.SelectboxColumn("ステータス", options=STATUS_OPTIONS, required=True),
                    "close": st.column_config.NumberColumn("現在値(円)", format="%,.1f"),
                    "shares": st.column_config.NumberColumn("保有株数", min_value=0, step=100, format="%,d"),
                    "avg_cost": st.column_config.NumberColumn("取得単価(円)", min_value=0.0, step=1.0, format="%,.1f"),
                    "stop_loss": st.column_config.NumberColumn(f"損切ライン(円) [-{sl_pct:.1f}%]", min_value=0.0, step=10.0, format="%,.1f"),
                    "target_price": st.column_config.NumberColumn(f"利確目安(円) [+{tp_pct:.1f}%]", min_value=0.0, step=10.0, format="%,.1f"),
                    "pnl_yen": st.column_config.NumberColumn("評価損益(円)", format="%+,.0f"),
                    "pnl_pct": st.column_config.NumberColumn("損益率(%)", format="%+.2f%%"),
                    "yield_on_cost_pct": st.column_config.NumberColumn("取得利回り(%)", format="%.2f%%"),
                    "annual_div_yen": st.column_config.NumberColumn("年間配当(円)", format="%,.0f"),
                    "memo": st.column_config.TextColumn("戦略メモ", width="large"),
                },
            )
            if st.button("保有銘柄を保存", type="primary", key="save_held_btn"):
                _save_edited_subset(h_edited)

        # 保有銘柄クイック追加
        with st.expander("保有銘柄をクイック追加"):
            add_pool = watch_base if not watch_base.empty else view_df
            if not add_pool.empty:
                with st.form("quick_add_holding_form"):
                    qc1, qc2, qc3 = st.columns([2.5, 1.2, 1.5])
                    with qc1:
                        q_opts = [f"{r['code']} - {r['name']}" for _, r in add_pool.iterrows()]
                        q_sel = st.selectbox("銘柄", options=q_opts)
                    with qc2:
                        q_shares = st.number_input("保有株数", min_value=1, value=100, step=100)
                    with qc3:
                        q_code_preview = q_sel.split(" - ", 1)[0]
                        q_close_row = add_pool[add_pool["code"] == q_code_preview].iloc[0]
                        q_def_cost = float(q_close_row["close"]) if pd.notna(q_close_row["close"]) else 1000.0
                        q_cost = st.number_input("取得単価（円）", min_value=1.0, value=q_def_cost, step=1.0)
                    if st.form_submit_button("保有銘柄に追加", type="primary"):
                        q_code = q_sel.split(" - ", 1)[0]
                        base_row = pd.DataFrame([{
                            "code": q_code,
                            "status": "保有中",
                            "entry_price": q_close_row.get("entry_price"),
                            "stop_loss": q_close_row.get("stop_loss"),
                            "target_price": q_close_row.get("target_price"),
                            "shares": q_shares,
                            "avg_cost": q_cost,
                            "memo": str(q_close_row.get("memo") or ""),
                        }])
                        merged = normalize_plan_df(pd.concat([plan_df[plan_df["code"] != q_code], extract_edited_plans(base_row, plan_df)], ignore_index=True))
                        persist_trade_plans(merged)
                        st.session_state["plan_flash"] = ("success", f"`{q_code}` を保有銘柄に追加しました（{q_shares:,}株 @ {q_cost:,.1f}円）。")
                        st.rerun()

    # バックアップ / 復元
    b_dl, b_up = st.columns([1.8, 4])
    with b_dl:
        export_csv = plan_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "プランCSVをバックアップ",
            data=export_csv,
            file_name="trade_plan.csv",
            mime="text/csv",
            use_container_width=True,
        )
    if is_cloud_environment():
        with b_up:
            with st.expander("バックアップCSVから復元（クラウド版向け）"):
                uploaded = st.file_uploader("trade_plan.csv をアップロード", type=["csv"], key="plan_upload")
                if uploaded is not None:
                    try:
                        loaded = normalize_plan_df(pd.read_csv(uploaded, encoding="utf-8-sig"))
                        persist_trade_plans(loaded)
                        st.session_state["plan_flash"] = ("success", f"{len(loaded)}銘柄のプランを読み込みました。")
                        st.rerun()
                    except Exception as err:
                        st.error(f"CSVの読み込みに失敗しました: {err}")

    # 購入株数 & リスク計算ツール（資金管理）
    st.divider()
    st.subheader("購入株数＆リスク計算ツール（資金管理）")
    calc_c1, calc_c2, calc_c3, calc_c4, calc_c5 = st.columns(5)
    with calc_c1:
        calc_options = [f"{r['code']} - {r['name']}" for _, r in combined_view.iterrows()]
        calc_sel = st.selectbox("対象銘柄", options=calc_options, key="pos_calc_stock")
        calc_code = calc_sel.split(" - ", 1)[0]
        calc_row = combined_view[combined_view["code"] == calc_code].iloc[0]
        default_entry = float(calc_row["entry_price"]) if pd.notna(calc_row["entry_price"]) else (float(calc_row["close"]) if pd.notna(calc_row["close"]) else 1000.0)
        default_stop = float(calc_row["stop_loss"]) if pd.notna(calc_row["stop_loss"]) else round(default_entry * (1.0 - sl_pct / 100.0), 1)
        default_target = float(calc_row["target_price"]) if pd.notna(calc_row["target_price"]) else round(default_entry * (1.0 + tp_pct / 100.0), 1)
    with calc_c2:
        capital_yen = st.number_input("投資上限額（円）", min_value=10_000, max_value=100_000_000, value=1_000_000, step=100_000)
    with calc_c3:
        risk_pct = st.number_input("許容損失率（%）", min_value=0.1, max_value=20.0, value=2.0, step=0.5)
    with calc_c4:
        c_entry = st.number_input("購入目安（円）", min_value=1.0, value=default_entry, step=10.0, key=f"c_entry_{calc_code}_{sl_pct:.1f}")
    with calc_c5:
        c_stop = st.number_input("損切ライン（円）", min_value=1.0, value=default_stop, step=10.0, key=f"c_stop_{calc_code}_{sl_pct:.1f}")
    c_target = st.number_input("利確目安（円・任意）", min_value=0.0, value=default_target, step=10.0, key=f"c_target_{calc_code}_{tp_pct:.1f}")

    pos = calc_position_size(capital_yen, risk_pct, c_entry, c_stop, c_target if c_target > 0 else None, lot_size=100)
    if not pos["valid"]:
        st.warning(pos["error"])
    else:
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("推奨購入株数", f"{pos['shares']:,} 株")
        p2.metric("必要資金（円）", f"{pos['investment_yen']:,.0f}")
        p3.metric("想定最大損失（円）", f"-{pos['max_loss_yen']:,.0f}", delta=f"-{pos['max_loss_pct_of_capital']:.2f}%")
        p4.metric("想定利益（円）", fmt_metric(pos["expected_profit_yen"], "", decimals=0, comma=True))
        p5.metric("リスクリワード比", fmt_metric(pos["rr_ratio"], "x", decimals=2))

    # 個別プランのチャート可視化
    if not configured_df.empty and not history_df.empty:
        st.divider()
        st.subheader("価格ラインの可視化")
        chart_options = [
            f"{r['code']} - {r['name']}（{r['signal']}）"
            for _, r in configured_df.iterrows()
        ]
        selected_chart = st.selectbox("確認する銘柄", options=chart_options, key="plan_chart_select")
        chart_code = selected_chart.split(" - ", 1)[0]
        plan_row = configured_df[configured_df["code"] == chart_code].iloc[0]
        stock_hist = history_df[history_df["code"] == chart_code].sort_values("date").copy()

        if not stock_hist.empty:
            fig_plan = go.Figure()
            fig_plan.add_trace(
                go.Scatter(
                    x=stock_hist["date"],
                    y=stock_hist["close"],
                    mode="lines",
                    name="終値",
                    line=dict(width=2.4, color="#38bdf8"),
                )
            )
            if pd.notna(plan_row["entry_price"]):
                fig_plan.add_hline(
                    y=float(plan_row["entry_price"]),
                    line_dash="dash",
                    line_color="#22c55e",
                    annotation_text=f"購入目安 {plan_row['entry_price']:,.1f}円",
                    annotation_position="top left",
                )
            if pd.notna(plan_row["stop_loss"]):
                fig_plan.add_hline(
                    y=float(plan_row["stop_loss"]),
                    line_dash="dash",
                    line_color="#ef4444",
                    annotation_text=f"損切ライン {plan_row['stop_loss']:,.1f}円",
                    annotation_position="bottom left",
                )
            if pd.notna(plan_row["target_price"]):
                fig_plan.add_hline(
                    y=float(plan_row["target_price"]),
                    line_dash="dot",
                    line_color="#06b6d4",
                    annotation_text=f"利確目安 {plan_row['target_price']:,.1f}円",
                    annotation_position="top right",
                )
            fig_plan.update_layout(
                height=380,
                xaxis_title="日付",
                yaxis_title="株価（円）",
                hovermode="x unified",
                margin=dict(l=20, r=20, t=28, b=20),
            )
            st.plotly_chart(fig_plan, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="JP Stock Screener",
        page_icon="📊",
        layout="wide",
    )

    snapshot_df, history_df = load_data()
    render_header(snapshot_df)
    filters = render_sidebar(snapshot_df, history_df)

    tab_list, tab_plan, tab_compare, tab_analysis, tab_detail, tab_watchlist = st.tabs(
        ["一覧", "監視プラン", "比較", "分析", "個別詳細", "銘柄管理"]
    )

    if snapshot_df.empty:
        with tab_list:
            st.warning(
                "データファイル（`data/latest_snapshot.csv`）がまだ作成されていません。\n\n"
                "ローカル環境の場合は左サイドバーの「今すぐデータ更新」ボタンを押すか、"
                "ターミナルで以下を実行してください。"
            )
            st.code("python fetch_data.py --backfill", language="bash")
        with tab_plan:
            render_plan_tab(snapshot_df, history_df)
        with tab_compare:
            st.info("データがまだありません。")
        with tab_analysis:
            st.info("データがまだありません。")
        with tab_detail:
            st.info("データがまだありません。")
        with tab_watchlist:
            render_watchlist_tab()
        return

    filtered_df = apply_filters(snapshot_df, filters)

    with tab_list:
        render_list_tab(snapshot_df, filtered_df, history_df)
    with tab_plan:
        render_plan_tab(snapshot_df, history_df)
    with tab_compare:
        render_compare_tab(snapshot_df, history_df)
    with tab_analysis:
        render_analysis_tab(filtered_df, history_df, filters)
    with tab_detail:
        render_detail_tab(snapshot_df, history_df)
    with tab_watchlist:
        render_watchlist_tab()


if __name__ == "__main__":
    main()
