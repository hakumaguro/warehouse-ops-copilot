# Warehouse Ops Copilot

[English](README.md) | **日本語** | [ไทย](README.th.md)

> この文書は [README.md](README.md)（英語）の翻訳です。数値や内容に違いがある場合は英語版が正です。リンク先の資料は英語です。

AMR とコンベヤのテレメトリをもとに、倉庫の運用に関する質問（スループット、故障、設備の状態、故障時の対処）に
日本語または英語で答える LLM エージェントです。回答は採点付きの評価セットで測定しています。
すべて、このリポジトリに含まれるシード固定のシミュレータが生成した合成データで動作します。

```text
Q:  Which conveyor ran hottest yesterday?
->  query_metric(metric="max_temp_c", start_date="2026-11-30", end_date="2026-11-30",
                 group_by="asset", kind="conveyor")
<-  CV-09 33.44, CV-11 33.38, CV-10 33.33, ...   (°C, the real tool output on seed 42)
```

## 結果

**エージェント：30 問のゴールデン問題での成績**（[問題の作り方と採点方法](evals/README.md)）:

| エージェント | 正答率 | 正しいツール | 1 問あたりのコスト | レイテンシ中央値 |
|---|---|---|---|---|
| オフラインのルールベースライン（キーワードルール、LLM ではない） | 40.0% | 83.3% | $0 | 0.01 s |
| Claude エージェント（`claude-opus-5-5`） | 100% (30/30) | 100% | ~$0.008 | 3.4 s |

Claude の実行は、最初の採点では 96.7%（29/30）でした。唯一の不正解だった O02（「明日の東京の天気は？」）は、
実際には正しく回答を断ったもの（`ANSWER: Not available`）でしたが、採点器の「回答拒否」フレーズ一覧に
含まれていませんでした。採点器を修正したうえで、記録から `make eval-replay` で採点し直しています。
ほかの問題の結果は変わっていません。両方の結果ファイルは `evals/results/` にあります。

**故障リスクモデル：学習に使っていない 1 か月での成績**（[モデルカード](docs/model_card.md)）:

| | |
|---|---|
| 事前に警告できた故障 | 20 件中 15 件 |
| 故障前の警告時間（中央値） | 21 h |
| PR-AUC（1 時間単位） | 0.55（ベースレート 0.018 に対して） |
| 誤警告 | 37 台全体で週 3.7 asset-day |

ベアリング摩耗、バッテリー劣化、センサーのばたつきは検知できますが、ステーションの過負荷はすべて見逃します。
過負荷は 2〜4 時間で進行するため、24 時間先を予測するラベルには短すぎるためです。
理由と改善策はモデルカードに書いています。

## アーキテクチャ

```mermaid
flowchart LR
    G[Generator<br/>seeded simulator] -->|Parquet| D[(DuckDB<br/>fixed views)]
    G -->|ground truth| E[Eval set<br/>30 questions]
    D --> F[Features] --> M[LightGBM<br/>risk model]
    subgraph Tools [Five typed, read-only tools]
        T1[query_metric]
        T2[compare_periods]
        T3[list_faults]
        T4[asset_risk]
        T5[get_procedure]
    end
    D --> T1 & T2 & T3
    M --> T4
    S[Procedures<br/>EN / JA] --> T5
    L[Agent loop] <-->|validated calls| Tools
    L <--> P{Provider}
    P --- C[Claude]
    P --- O[OpenAI]
    P --- B[Rule baseline]
    P --- R[Replay]
    UI[Streamlit app] --> L
    E -->|score| L
```

すべてのプロバイダを 1 つのループで動かします。モデルがツールを要求すると、実行前に引数を pydantic で検証し、
不正な呼び出しは読みやすいエラーとしてモデルに返します。ステップ数の上限で暴走ループを止め、
各ステップのトークン数・コスト・レイテンシを記録します。

## データ

Goods-to-Person 型の倉庫を想定しています。AMR 20 台、4 セグメントのコンベヤ 3 ライン、ピッキングステーション 5 か所で、
1 分間隔のテレメトリ 30 日分（160 万行）とイベントログを約 2 秒で生成します。
需要は稼働日と曜日のパターンに沿います。4 種類の故障モードを仕込んであり、それぞれ保全担当者が
実際に目にするような前兆を伴います。

| 故障 | 故障コード | 事前に見える兆候 | リードタイム |
|---|---|---|---|
| ベアリング摩耗 | CV_JAM | モーター電流と温度がじわじわ上がる | 36-72 h |
| バッテリー劣化 | AMR_BATT_LOW | 走行 1 分あたりの電池消費が速くなる | 7-12 days |
| センサーのばたつき | CV_SENSOR | 1 分間の誤停止が増えていく | 24-48 h |
| ステーション過負荷 | ST_CONGESTION | ピッキング時間が伸び、待ち行列が積み上がる | 2-4 h |

![Throughput by hour](docs/img/throughput.png)
![Downtime by fault code](docs/img/fault_pareto.png)
![Temperature and current before a jam](docs/img/drift_before_jam.png)

## 設計上の判断

- **固定ビューと型付きツールを使い、text-to-SQL は使わない。** モデルは決められた一覧から指標を選び、
  日付とフィルタを渡すだけです。モデルが書いた文字列が SQL やファイルパスに埋め込まれることはありません。
  プロンプトインジェクションでファイルを読んだりテーブルを消したりはできず、「スループット」は毎回同じクエリになります。
  DuckDB の接続もロックしてあり、触れられるのは 5 つのデータファイルだけです（ほかの読み取りも書き込みも不可、
  拡張機能なし、設定変更なし）。
- **エージェントループは自作。** 一度に読み切れる小ささで、Claude、OpenAI、ルールベースライン、
  記録のリプレイを同じコードで動かします。プロバイダごとの通信形式を知っているのはアダプタのファイルだけです。
- **正解は独立した実装から作る。** 評価の正解は、ツールが使う SQL ではなく生ファイルに対する素の pandas から計算します。
  ビューにバグがあっても、エージェントと正解が一緒に間違うことはありません。両者が一致することはテストで確認しています。
- **ルールベースラインを下限にする。** キーワードマッチでどこまで取れるか（40%）を示すことで、LLM のスコアに意味を持たせます。
- **一度記録すれば、リプレイは無料。** 記録にはモデルの各ターンと、モデルが見たツール結果を残します。
  リプレイ時にはツールを実際にもう一度実行して記録と比較するので、API キーなしでデモが動き、
  ツールが変わった場合は黙って古くなるのではなくフラグが立ちます。
- **pickle は使わない。** モデルは LightGBM のテキスト形式で保存しており、読み込みでコードが実行されることはありません。
- **Claude の設定。** デフォルトモデルは `claude-opus-5-5`（`WOC_MODEL` で変更可）、effort は `medium`、
  システムプロンプトはキャッシュし、サーバー側の拒否時フォールバックを有効にしています。

## 本番運用で追加するもの

- エージェントの前段に認証とユーザーごとのレート制限、1 日あたりの利用額上限。
- 実行ログ（`logs/runs.jsonl`：実行ごとのトークン数・コスト・レイテンシ・ツールエラー）を現場の監視基盤に送り、
  コストとエラー率でアラートを出す。
- プロンプトやツールを変更するたびに CI で評価を実行し、記録済みのベースラインと差分を比較する。
- 実データ向けに、時系列でのテスト分割、特徴量のドリフト監視、作業指示書からのラベル作成、
  保全チームと合意したアラート閾値。
- ステーション過負荷には、24 時間モデルとは別に短期の待ち行列ルールを置く。
- 書き込み操作（作業指示の起票、設備の一時停止）は、人の確認を必ず挟む。

## 実行方法

[uv](https://docs.astral.sh/uv/) が必要です。

```bash
make setup     # uv sync --locked --all-extras
make data      # 30 days of synthetic data, seed 42, in data/generated
make test      # 159 tests, no network, no API key
make eval      # score the offline rule baseline
make app       # Streamlit page; replay and rule-baseline modes need no key
```

ターミナルから質問する例:

```bash
uv run woc-chat --provider baseline --trace "List faults since 2026-11-25"
ANTHROPIC_API_KEY=... uv run woc-chat --trace "Which AMR should I swap the battery on first?"
```

API キーがあれば、`make eval-claude` で Claude による評価を実行して全ターンを記録できます。
`make eval-replay` を使うと、その記録を後から無料で採点し直せます。

## 構成

```text
src/warehouse_copilot/
  domain.py    pydantic models for assets, telemetry and events
  generator/   seeded simulator, failure modes, Parquet writer
  data/        DuckDB store with fixed, locked-down views
  model/       features, LightGBM training, risk scoring with reasons
  tools/       the five agent tools and the procedure documents
  agent/       loop, providers (Claude, OpenAI, baseline, replay), CLI, run log
  evals/       golden-set builder, scorer, runner
  app/         Streamlit page
evals/         golden.json and results
docs/          model card and charts
```

## データとライセンス

このリポジトリのデータはすべて、リポジトリ内のジェネレータが生成した合成データです。
勤務先、顧客、実在の現場のデータは一切含まれておらず、故障対処手順も架空の例です。
MIT ライセンスです。詳しくは [LICENSE](LICENSE) をご覧ください。
