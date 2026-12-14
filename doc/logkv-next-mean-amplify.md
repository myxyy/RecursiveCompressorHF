# Copying / Selective Copying：next Query・mean Key・増幅（2026-11-21）

**2026-11-22 01:51 JSTに両タスクの訓練・評価を正常終了。実行時間は2時間1分20秒。**
各50,000 steps、best/finalの計164評価セルが完了し、GPUは解放済み。
完了後の独立再集計、checkpoint・固定ソース・集計コードのhash照合も成功した。

Selective Copyingの短〜中距離では固定減衰の対照から大きく改善した。
一方、Copyingの長距離外挿とSelectiveの長距離での桁保持は悪化した。
この構成を全距離での改善と判断する結果ではない。

## 完了結果

以下は**final（50,000 steps）**の完全一致数。各セル256例。
対照は既存のConv4・固定減衰構成。同じ初期重みだが実装revisionは異なる。

| T | Copying 今回 | Copying 対照 | Selective 今回 | Selective 対照 |
|---:|---:|---:|---:|---:|
| 64 | 256 | 256 | 256 | 112 |
| 256 | 256 | 256 | 255 | 35 |
| 1,024 | 256 | 256 | 224 | 19 |
| 2,048 | 255 | 256 | 59 | 30 |
| 8,192 | 7 | 256 | 0 | 11 |
| 131,072 | 0 | 256 | 0 | 0 |

T=131,072の桁精度はCopyingが52.70%（対照100%）、Selectiveが12.85%（対照48.24%）。
Selectiveはこの距離で8種類の記憶数字を一様に当てる12.5%付近まで低下した。
「Selectiveは両方0/256だから同等」とは言えず、残っている桁情報にも差がある。

Copying bestはstep37,000、Selective bestはstep47,300。
bestは訓練中の100-step区間指標で選ばれ、保持距離評価で最良のcheckpointを意味しない。
例えばSelectiveのT1,024はbestで3/256・桁精度69.96%だが、finalでは224/256・98.55%。
今回もbest/finalの両方を見る必要がある。
Copying bestは評価したT≤2,048の各点で256/256、T3,072では253/256、
T8,192以降の評価点では完全一致0〜1/256となった。

![best/finalの長さ汎化と固定減衰対照](experiments/logkv-next-mean-amplify-20261121/results/comparison.png)

3要素（Query位置・Key圧縮・レベル補正）を同時に変えているため、改善・悪化の原因は分離できない。
学習seedは1個で、対照も過去実装の結果。新しい圧縮方式の長距離劣化を増幅だけの影響と断定しない。
学習Tの上限は2,028で、今回の改善と長距離外挿の低下を区別する。
追加の学習・アブレーション・16M評価は実行していない。

- [全164セルの比較](experiments/logkv-next-mean-amplify-20261121/results/comparison.json)
- [完了後の独立監査](experiments/logkv-next-mean-amplify-20261121/completion-review.json)
- [監査コード](experiments/logkv-next-mean-amplify-20261121/review_completed.py)
- [実行完了記録](experiments/logkv-next-mean-amplify-20261121/results/completed-run.json)

ユーザー指定の`--compression-query next --compression-key mean --level-amplify`で、
CopyingとSelective Copyingを独立に訓練・評価する。
作業時のmainは`72903fa`。Copying共通trainerにも圧縮引数を接続し、
Selectiveの明示task経由でも同じ設定を使えるようにした。

## 条件

| 項目 | 設定 |
|---|---|
| モデル | LogKV、2層、d512、FF1024、8 heads、C4、5,792,256 parameters |
| その他 | Conv4、gate/self有効、phaseなし、K/V再正規化なし |
| 圧縮 | next Query、算術平均Key、Attention平均Value、`+i log C` |
| タスク | 固定10桁、Copying / Selective Copyingを別々に訓練 |
| 学習 | 各50,000 steps、batch64、T=1..2028のloguniform、seed0 |
| 最適化 | AdamW、lr3e-4、warmup1000、clip1、全位置CE、BF16 autocast |
| 評価 | best/final、41点T=1..131072、各256例、seed12345、BF16重み |
| GPU | 0=Copying、1=Selective Copying、同時最大2枚 |

bestは既存trainerと同じ100-step区間のstring accuracy、token accuracy、-EMA lossの辞書順。
初期重みは完了済み`logkv-causal-conv-20260914/initial_model`と完全一致させる。
対照の固定減衰モデルは再訓練せず、保存済み評価値と比較する。
旧対照とはforward高速化など実装時点も異なるため、同一ソースでの厳密な単一要因比較とは区別する。

## 保存・実行

RAID保存先：`/mnt/raid0/RecursiveCompressor/experiments/logkv-next-mean-amplify-20261121/`。
`source/`にmodels/exp/依存情報、`initial_model/`に対照の初期重みを固定し、
`manifest.json`にhashを記録する。過去実験と既存runは変更しない。

制御コード：`exp/copying/compression_campaign.py`。
`--phase prepare`は空の新規保存先を作り、`--phase preflight`は各300 stepsと
最大Tのforward/backward、best/finalのT3/16/65各8例を検証する。
本実験は`--phase run`で2タスクを並行実行し、それぞれ訓練後にbest/finalを評価する。
事前計測に15%の余裕と評価1時間を加え、7.5時間未満の場合だけ起動できる。
GPU事前検証開始から7.5時間で停止し、自動リトライ・上書きは行わない。
8時間以上を要する見積もりなら、プロジェクト規約に従い実行前に確認する。

```bash
# 新しい実験フォルダを準備（既存フォルダへの再実行は拒否）
uv run --no-sync python -m exp.copying.compression_campaign --phase prepare \
  --root /mnt/raid0/RecursiveCompressor/experiments/logkv-next-mean-amplify-NEW

# 以下は上記root/sourceを作業ディレクトリとして実行
/home/myxy/RecursiveCompressor/.venv/bin/python -m exp.copying.compression_campaign \
  --phase preflight --root /mnt/raid0/RecursiveCompressor/experiments/logkv-next-mean-amplify-NEW
/home/myxy/RecursiveCompressor/.venv/bin/python -m exp.copying.compression_campaign \
  --phase run --root /mnt/raid0/RecursiveCompressor/experiments/logkv-next-mean-amplify-NEW
```

各タスクの`evaluation-best.json`と`evaluation-final.json`を分け、予測・正解も保存する。
保存予測から桁/文字列正答数を再計算し、通常評価器の集計との一致を確認する。
途中ファイルは`complete=false`、全評価点が終了すると`true`になる。

## 実行経過

- CLI接続と独立圧縮参照のCPUテスト：60 passed。
- 事前GPU検証成功：300 stepsはCopying 41.42秒 / Selective 40.00秒。
  最大割当は約12GB、余裕込み見積もりは3.205時間。
- 2026-11-21 23:50 JST、本訓練開始。supervisor PID 2313834。
  GPU0/1それぞれの最初の100-step指標は事前検証と一致。
  2026-11-22 01:51 JSTに本訓練・最終評価が完了した。
- `run.json`が現在の実行状態、`run-copying.log` / `run-selective-copying.log`がログ。
  各`exp/{task}/next-mean-amplify/train_log.jsonl`に学習指標を保存する。
- 完了後、固定した`analysis_code/summarize_compression.py`がCPUで164セルの予測を再集計し、
  `analysis/comparison.json`、`analysis/README.md`、`analysis/comparison.png`、`analysis/review.json`を作成した。
  追加の独立監査でも55個の固定ファイル、集計コード、4checkpointのhash、
  全評価セルと比較表の一致、両タスクの50k完走を確認した。
- [事前検証](experiments/logkv-next-mean-amplify-20261121/preflight.json)、
  [起動時点の記録](experiments/logkv-next-mean-amplify-20261121/run.json)、
  [固定ソース](experiments/logkv-next-mean-amplify-20261121/manifest.json)。
  起動記録はスナップショットであり、最新状態はRAID側の`run.json`を参照する。
