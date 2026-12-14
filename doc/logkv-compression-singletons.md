# LogKV圧縮変更の単独条件比較（2026-11-22）

ユーザー指定の3条件を単独で有効化し、CopyingとSelective Copyingの計6実験を実施した。
今回も全6 GPUの使用が明示的に許可されている。

**2026-11-22 15:34 JSTに全6実験が正常完了**。13:15開始、所要2時間19分14秒。
各50,000 stepsとbest/finalの評価を完走し、492評価セルを保存予測から独立に再集計した。
設定・初期重み・ソース・checkpoint hashも照合済み。全6 GPUは解放済み。

| 指定オプション | 実効設定（Query / Key / 補正） | 実験名 | Copying GPU | Selective GPU |
|---|---|---|---:|---:|
| `--compression-query next` | next / attention / 固定減衰 | next-attention-decay | 0 | 1 |
| `--compression-key mean` | last / mean / 固定減衰 | last-mean-decay | 2 | 3 |
| `--level-amplify` | last / attention / 固定増幅 | last-attention-amplify | 4 | 5 |

固定減衰は`-i log C`、固定増幅は`+i log C`。固定0・学習可能減衰は使わない。
各条件は従来標準last/attention/decayから1要素だけ変更し、Valueは常にAttention重み付き平均。

## 共通条件

[全条件あり](logkv-next-mean-amplify.md)、[1条件ずつ除去](logkv-compression-ablation.md)と同じ：
固定10桁、LogKV 2層、d512、FF1024、8 heads、C4、Conv4、gate/selfあり、phaseなし、
K/V再正規化なし。5,792,256 parameters、共通の未学習初期重み。

各50,000 steps、batch64、T=1..2028のloguniform、seed0、全位置CE、AdamW lr3e-4、
warmup1000、clip1、BF16 autocast。各実験は独立に最初から訓練し、過去の学習済み重みを引き継がない。
best/finalを41点T=1..131072、各256例、seed12345、BF16重みで評価する。
bestは訓練中の100-step区間指標で選ぶ。最終時点との性能差も併記する。

今回の6実験だけで492評価セル。今回と直前までの計7構成に従来標準の過去結果を合わせると、
3要素の全8組み合わせになる。ただし従来標準だけ実装revisionが古く、
同一ソースによる完全な2×2×2要因実験ではない。学習seedも各条件1個。
従来標準の再訓練・追加seed・16M評価は実施しない。

## 結果

以下はfinal（50,000 steps）。完全一致は10桁すべて正解した例数/256、桁精度は2,560桁中の正解率。
従来標準は過去実験の参照値で、実装revisionが異なる。

| 条件 | Copying T131072 完全一致 | Copying T131072 桁精度 | Selective T2048 完全一致 | Selective T131072 桁精度 |
|---|---:|---:|---:|---:|
| 従来標準（過去参照） | 256/256 | 100.00% | 30/256 | 48.24% |
| nextのみ | 256/256 | 100.00% | 30/256 | 46.60% |
| meanのみ | 0/256 | 27.46% | 0/256 | 13.24% |
| amplifyのみ | 1/256 | 67.54% | 137/256 | 18.28% |

SelectiveのT131072完全一致は、上記すべて0/256。

- **nextのみのCopyingはbest/finalとも全41評価点（T=1..131072）で256/256完全一致**。
  bestとfinalは異なる重み。Queryを次位置へずらす変更単独では、前回見られた長距離性能低下は起きなかった。
  Selectiveは従来標準より良い点と悪い点があり、全体的な改善とはいえない。
- meanのみでは両タスクの長距離性能が低い。Copyingはbestからfinalにかけて短いTでも低下し、
  T2048の完全一致は256/256→61/256、T131072の桁精度は38.32%→27.46%。
  bestを選んでも長距離の問題は残る。
- amplifyのみではSelectiveのT2048完全一致が137/256と従来標準の30/256を上回る一方、
  T131072の桁精度は18.28%まで低下する。CopyingもT8192は244/256だがT131072は1/256。
  中距離での改善と、より長い距離での性能低下を区別する必要がある。

bestは評価結果から選び直していない。訓練中の100-step区間指標
（string accuracy、token accuracy、負のEMA lossの辞書順）で選んだcheckpointは次のとおり。

| 条件 | Copying best step | Selective best step | Copying T131072 桁精度 best / final | Selective T131072 桁精度 best / final |
|---|---:|---:|---:|---:|
| nextのみ | 36,700 | 49,000 | 100.00 / 100.00% | 48.28 / 46.60% |
| meanのみ | 49,700 | 49,000 | 38.32 / 27.46% | 12.27 / 13.24% |
| amplifyのみ | 14,100 | 48,700 | 64.14 / 67.54% | 17.38 / 18.28% |

### 全8組み合わせの比較

すべてfinal、T131072。指定しない要素はlast / attention / 固定減衰。
Selectiveの完全一致は全条件0/256なので、桁精度を併記する。

| 有効な変更 | Copying 完全一致 | Copying 桁精度 | Selective 桁精度 |
|---|---:|---:|---:|
| なし（過去参照） | 256/256 | 100.00% | 48.24% |
| next | 256/256 | 100.00% | 46.60% |
| mean | 0/256 | 27.46% | 13.24% |
| amplify | 1/256 | 67.54% | 18.28% |
| next + mean | 0/256 | 18.98% | 11.52% |
| next + amplify | 1/256 | 67.34% | 35.90% |
| mean + amplify | 0/256 | 39.34% | 12.46% |
| next + mean + amplify | 0/256 | 52.70% | 12.85% |

同一ソースのnext単独とnext+mean、next+amplifyを比較しても、mean・amplifyの追加で
長距離性能が低下している。この条件ではAttention重み付きKey圧縮と固定減衰の組み合わせが
長距離保持に有利だった。meanとamplifyの組み合わせには相互作用もあり、各要素の効果を
単純に加算する解釈は適切ではない。1 seed・固定10桁の結果であり、言語モデルの品質や
mean圧縮の一般的な有効性まで結論するものではない。

[全1,312セルの比較JSON](experiments/logkv-compression-singletons-20261122/results/comparison-all.json)、
[代表点のbest/final表](experiments/logkv-compression-singletons-20261122/results/README.md)、
[bestのグラフ](experiments/logkv-compression-singletons-20261122/results/comparison-best.png)、
[finalのグラフ](experiments/logkv-compression-singletons-20261122/results/comparison-final.png)。
代表点の表とグラフのReferenceは全条件あり（next/mean/amplify）で、従来標準ではない。

## 実行・保存

RAID保存先：`/mnt/raid0/RecursiveCompressor/experiments/logkv-compression-singletons-20261122/`。

- `source/`、`initial_model/`：固定ソース・初期重み。前回のモデル・task・trainer・評価器と同一hashを検査。
- `reference/`：全条件ありの予測・正解・run設定と、前回アブレーションの比較値をコピーしてhashを固定。
- `exp/{task}/{variant}/`：訓練ログ、初期化記録、best/final checkpoint、評価予測。
- `preflight.json` / `run.json`：実行状態。各workerのログは`run-{variant}-{task}.log`。
- `analysis/comparison.json`、`README.md`、`comparison-best/final.png`、`review.json`：完了後の比較・監査。
- `analysis/comparison-all.json`：過去の全条件あり・除去条件・従来標準を含む1,312セル。
  従来標準は`last-attention-decay-historical`として識別する。

制御は`exp/copying/compression_ablation.py --suite single-only`。
新規rootへのprepare → 全6 GPUでpreflight → runの順。suite不一致・既存run上書きは拒否する。
各300 steps、最大T2028のforward/backward、短いbest/final評価を事前検証する。
実測に15%余裕と評価1時間を加え、7.5時間未満の見積もりなら本実験を開始。
事前検証開始から7.5時間を上限に停止し、自動リトライしない。

```bash
uv run --no-sync python -m exp.copying.compression_ablation --phase prepare --suite single-only \
  --root /mnt/raid0/RecursiveCompressor/experiments/logkv-compression-singletons-NEW

# 上記root/sourceを作業ディレクトリとして実行
/home/myxy/RecursiveCompressor/.venv/bin/python -m exp.copying.compression_ablation \
  --phase preflight --suite single-only --root /mnt/raid0/RecursiveCompressor/experiments/logkv-compression-singletons-NEW
/home/myxy/RecursiveCompressor/.venv/bin/python -m exp.copying.compression_ablation \
  --phase run --suite single-only --root /mnt/raid0/RecursiveCompressor/experiments/logkv-compression-singletons-NEW
```

## 検証・進捗

- CPU：79 passed。単独3条件の設定、両タスクでの小規模訓練・保存、圧縮の独立参照を検証。
- 全6条件で事前検証成功。300 stepsは41.38〜45.84秒、最大割当は約11.8〜12.2 GiB。
  訓練・評価の余裕込み見積もりは約3.44時間。
- **2026-11-22 13:15〜15:34 JSTに本訓練・評価が完了**。起動時supervisor PID 2870310。
  各50,000 steps、12 checkpoint、492評価セルを検査済み。
- 全6実験の最初の100-step指標は事前検証と完全一致し、保存configも予定と一致。
  [起動後の検証記録](experiments/logkv-compression-singletons-20261122/launch-review.json)。
- [事前検証](experiments/logkv-compression-singletons-20261122/preflight.json)、
  [起動時点の記録](experiments/logkv-compression-singletons-20261122/run.json)、
  [固定ソースと比較データ](experiments/logkv-compression-singletons-20261122/manifest.json)。
  起動時点の記録はそのまま保持し、[完了時点の記録](experiments/logkv-compression-singletons-20261122/results/completed-run.json)を別途保存。
- [自動監査](experiments/logkv-compression-singletons-20261122/results/review.json)と
  [独立監査](experiments/logkv-compression-singletons-20261122/completion-review.json)がともに成功。
  [独立監査コード](experiments/logkv-compression-singletons-20261122/review_completed.py)は65ファイルのhash、
  設定・共通初期化・best選択・checkpointとの対応、保存予測からの全指標再集計、正解列の一致、
  過去結果を含む全1,312セルの集計整合性を確認する。RAID側の完了成果物は変更していない。
