# 日本株自動取得＆Streamlit分析ダッシュボード

GitHub Actions で日本株の株価・財務指標・テクニカル指標を平日毎日自動取得して CSV 保存し、Streamlit でスクリーニング・可視化・個別分析を行うツールです。

---

## ディレクトリ構成

```text
jp-stock-dashboard/
├── .github/
│   └── workflows/
│       └── daily_update.yml   # GitHub Actions（平日 18:17 JST 自動実行・手動実行）
├── data/
│   ├── watchlist.csv          # 監視銘柄リスト（手動で追加・編集）
│   ├── stock_history.csv      # 履歴データ（自動生成・冪等更新）
│   └── latest_snapshot.csv    # 最新データ（自動生成・ダッシュボード表示用）
├── app.py                     # Streamlit ダッシュボード
├── fetch_data.py              # データ取得・指標計算・CSV保存スクリプト
├── requirements.txt           # 依存ライブラリ（Python 3.11 推奨）
├── .gitignore                 # Git管理除外設定
└── README.md                  # 本手順書
```

---

## 主な機能

### 1. データ取得・保存（`fetch_data.py`）
- **対象銘柄**：`data/watchlist.csv` に記載した銘柄コード（`141A` のような英字入りコードにも対応）。
- **取得ライブラリ**：`yfinance`（無料で日次株価＋PER/PBR/配当利回り/時価総額/ROEを取得）。
- **計算するテクニカル指標**：
  - 25日・75日移動平均値および乖離率（%）
  - RSI(14)（Wilder法による指数平滑計算）
  - 前日比（%）
  - 出来高倍率（当日出来高 ÷ 過去25日平均出来高）
- **初回バックフィル**：`stock_history.csv` が未作成の状態で実行すると、自動的に過去180日分の株価・テクニカル指標を一括取得します（手動で `--backfill` を指定することも可能）。
  - ※ 過去日への将来情報リークを防ぐため、PER・PBR・配当利回り・時価総額・ROE の財務指標は最新営業日のみ保存し、過去日は欠損値（空欄）とします。
- **冪等性・祝日対策**：実行日ではなく「取引所の最新営業日」を `date` とし、`(date, code)` の重複は上書き保存するため、祝日や同日再実行でもデータが増殖しません。
- **レート制限対策**：リクエスト間に 1.5〜3.0 秒のランダム待機と、失敗時の指数バックオフリトライ（最大3回）を実装しています。

### 2. Streamlit ダッシュボード（`app.py`）
- **サイドバー条件**：PER上限、PBR上限、配当利回り下限、出来高下限、RSI(14)範囲、25日・75日移動平均乖離率、業種フィルタ、**欠損値を含む銘柄を表示するトグル（初期値 ON）**。
- **【一覧】タブ**：キーワード検索（コード／銘柄名）、ソート対応テーブル、絞り込み結果の CSV ダウンロード（Excelで文字化けしない UTF-8 BOM）。
- **【分析】タブ**：PER vs PBR 散布図、25日乖離率 vs RSI(14) 散布図、条件合致銘柄数の日次推移グラフ。
- **【個別詳細】タブ**：選択銘柄の終値・25日/75日移動平均線、出来高推移、RSI(14)推移、PER/PBR履歴推移。
- **ローカル専用「今すぐデータ更新」ボタン**：ローカル環境でのみ有効化され、Streamlit Community Cloud 上では自動で無効化されます。

---

## ローカルでの起動方法

### 1. 仮想環境の作成とライブラリインストール

**Windows (PowerShell):**
```powershell
cd jp-stock-dashboard
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
cd jp-stock-dashboard
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. 初回データ取得（過去約6ヶ月分を含む）

```bash
python fetch_data.py --backfill
```

※ `data/stock_history.csv` と `data/latest_snapshot.csv` が作成されます。
※ 2回目以降の日次更新は `python fetch_data.py` のみで最新営業日分を追記・更新します。

### 3. ダッシュボード起動

```bash
streamlit run app.py
```

ブラウザが自動で開きます（開かない場合はターミナルに表示される `http://localhost:8501` にアクセス）。

---

## 監視銘柄の追加・編集方法

`data/watchlist.csv` をエディタで開いて行を追加・編集します。

```csv
code,name,sector,note
8031,三井物産,卸売業,総合商社・高配当バリュー
141A,トライアルHD,小売業,英字入りコード確認用
```

- `code`（必須）：東証の銘柄コード（`.T` は不要）。
- `name`（任意）：日本語表示名。空欄の場合は Yahoo Finance の英語名が表示されます。
- `sector`（任意）：業種（ダッシュボードの絞り込みや散布図の色分けに使用）。
- `note`（任意）：メモ欄。

---

## GitHub にプッシュして Actions を有効化する手順

### 1. GitHub で新規リポジトリを作成
GitHub にログインし、`New repository` からリポジトリ（例：`jp-stock-dashboard`）を作成します（Public / Private どちらでも可）。

### 2. ローカルのコードを GitHub へプッシュ
```bash
git init
git add .
git commit -m "Initial commit: JP stock dashboard"
git branch -M main
git remote add origin https://github.com/<あなたのユーザー名>/<リポジトリ名>.git
git push -u origin main
```

### 3. Actions の書き込み権限を有効化（重要）
リポジトリ画面で以下を設定してください。これを忘れると `git push` 時に権限エラーになります。

1. GitHub リポジトリ上部の **Settings** をクリック
2. 左メニューの **Actions** → **General** をクリック
3. **Workflow permissions** までスクロール
4. **Read and write permissions** を選択
5. **Save** をクリック

### 4. 手動実行で動作確認
1. リポジトリ上部の **Actions** タブをクリック
2. 左一覧の **Daily JP Stock Update** を選択
3. 右側の **Run workflow** → （初回に過去分も取りたい場合は `backfill` を `true` に変更）→ 緑の **Run workflow** をクリック
4. 処理が緑のチェックマークで完了すれば成功です。`data/` 配下の CSV が自動コミットされます。

### 5. 自動実行スケジュールについて
- 平日（月〜金）の **日本時間 18:17 ごろ**（UTC `09:17`）に自動実行されます。
- GitHub Actions の混雑状況により、数分〜数十分ずれて実行されることがあります。
- 日本の祝日に実行された場合は最新営業日が前回と同一のため、差分がない場合はコミットを自動的にスキップします。

---

## （任意）Streamlit Community Cloud への公開手順

1. [Streamlit Community Cloud](https://share.streamlit.io/) に GitHub アカウントでログイン
2. **New app** をクリック
3. 作成したリポジトリ・ブランチ（`main`）・メインファイル（`app.py`）を指定して **Deploy!**
4. 公開後は GitHub Actions が CSV を更新するたびに、ダッシュボードのデータも最新化されます。

---

## トラブルシューティング

- **一部銘柄の取得に失敗する**：`yfinance` の一時的なレート制限（HTTP 429）や Yahoo Finance 側の欠損が原因のことがあります。`fetch_data.py` はリトライした上で該当銘柄のみスキップし、他銘柄のデータは保存します。
- **PER・ROE・配当利回りが空欄になる**：赤字・成長株（例：`4565`）や上場直後の銘柄では Yahoo Finance 側に指標がないのが正常です。サイドバーの「欠損値（NaN）を含む銘柄も表示する」トグルで表示を制御できます。
- **ExcelでCSVを開くと文字化けする**：出力CSVは UTF-8（BOM付き）で保存しているため、通常はそのまま開けます。文字化けする場合は Excel の「データ」→「テキストまたはCSVから」で UTF-8 を指定してください。
