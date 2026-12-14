# LogKV圧縮3要素のアブレーション（2026-11-22）

**2026-11-22 04:25 JSTに6実験が正常終了。所要2時間20分14秒。**
各50,000 stepsとbest/finalの全492評価セルを完了し、全GPUを解放した。
終了後に独立したコードで再集計し、12checkpoint、64固定ファイル、共通初期重み、
前回の正解列・比較表との一致、bestの選択基準も検証した。

今回の範囲では、平均KeyをAttention重み付きKeyに戻すと長距離の桁保持が改善した。
一方、next/meanのまま増幅を固定減衰へ戻すと悪化した。
Queryをlastへ戻す効果はcheckpointにより変わり、単純な優劣を判断できない。

## 完了結果

比較基準「全条件あり」は前回のnext/mean/amplify。以下はfinal（50,000 steps）。
完全一致数の分母は256、桁精度の分母は2,560。

| 構成 | Copying T8,192 完全一致 | Copying T131,072 桁精度 | Selective T1,024 完全一致 | Selective T131,072 桁精度 |
|---|---:|---:|---:|---:|
| 全条件あり（前回） | 7/256 | 52.70% | 224/256 | 12.85% |
| nextを外す：last/mean/amplify | 0/256 | 39.34% | 2/256 | 12.46% |
| meanを外す：next/attention/amplify | 44/256 | 67.34% | 4/256 | 35.90% |
| amplifyを外す：next/mean/decay | 0/256 | 18.98% | 0/256 | 11.52% |

### Key平均の除去

長距離で残る桁情報が増えた。CopyingのT8,192はbestで184/256（前回0/256）、
finalで44/256（前回7/256）。T131,072の桁精度もbest 63.79%、final 67.34%で、
前回の56.91% / 52.70%を上回った。Selectiveの同距離は34.80% / 35.90%
（前回12.70% / 12.85%）。ただし同距離での完全一致はCopying best/finalが0/1例、
Selectiveは両方0例で、長距離の完全復元に成功したわけではない。

SelectiveのT1,024ではbestが162/256（前回3/256）なのに対し、finalは4/256
（前回224/256）。平均Keyを外すことで全距離・全checkpointが改善するという結果ではない。

### 増幅の除去

next/meanを維持して`+i log C`から`-i log C`へ変えると、
SelectiveのT64完全一致はbest/finalで149/135例（前回256/256例）、
T256は9/4例（前回249/255例）、T1,024は0/0例（前回3/224例）だった。
Copyingも長距離の桁保持が悪化した。単に増幅を取り除けば前回の劣化が直る、という仮説は支持されない。
これは固定0との比較ではない。

### Query位置とcheckpoint依存性

last/mean/amplifyのSelective bestはT1,024で254/256、T2,048で220/256と良好だが、
finalはそれぞれ2/256、1/256へ低下した。前回next/mean/amplifyの同じ数値は
bestが3/0例、finalが224/59例だった。したがってfinalだけを見てnextが常に優れる、
bestだけを見てlastが常に優れる、とは判断できない。

| 構成 | Copying best step | Selective best step |
|---|---:|---:|
| 全条件あり（前回） | 37,000 | 47,300 |
| last/mean/amplify | 45,600 | 47,700 |
| next/attention/amplify | 47,100 | 48,700 |
| next/mean/decay | 46,900 | 49,000 |

bestは訓練区間指標で選んだもので、評価用の長距離スコアを用いた選択ではない。
同一seed・初期重み・ソースで各1要素を変えた比較だが、複数seedの統計的な結論ではなく、
他の組み合わせでの効果や相互作用は未測定。
従来標準last/attention/decayのCopying T131,072=256/256という過去結果には回復していない
（従来標準は実装revisionが異なる参考比較）。追加実験は起動していない。

![final比較](experiments/logkv-compression-ablation-20261122/results/comparison-final.png)

![best比較](experiments/logkv-compression-ablation-20261122/results/comparison-best.png)

- [全492セルの比較](experiments/logkv-compression-ablation-20261122/results/comparison.json)
- [独立した完了監査](experiments/logkv-compression-ablation-20261122/completion-review.json)
- [監査コード](experiments/logkv-compression-ablation-20261122/review_completed.py)
- [完了状態](experiments/logkv-compression-ablation-20261122/results/completed-run.json)

ユーザー依頼の3条件×Copying/Selective Copying、計6実験。
この実験について全6 GPUの利用が明示的に許可されている。
比較基準は完了済みの[next/mean/amplify](logkv-next-mean-amplify.md)で、基準の再訓練は行わない。

## 条件とGPU割り当て

| 実験名 | 圧縮Query | 圧縮Key | レベル補正 | Copying GPU | Selective GPU |
|---|---|---|---|---:|---:|
| last-mean-amplify | last（nextを外す） | mean | `+i log C` | 0 | 1 |
| next-attention-amplify | next | attention（meanを外す） | `+i log C` | 2 | 3 |
| next-mean-decay | next | mean | `-i log C`（増幅を外す） | 4 | 5 |

増幅を外した条件は、固定0ではなく既定の固定減衰。`--no-level-bias`は使わない。
いずれも追加パラメータなし、ValueはAttention重み付き平均。

共通設定は前回と同じ：固定10桁、2層、d512、FF1024、8 heads、C4、Conv4、gate/selfあり、
phaseなし、K/V再正規化なし。各50,000 steps、batch64、seed0、T=1..2028のloguniform、
全位置CE、AdamW lr3e-4、warmup1000、clip1、BF16 autocast。
同じ未学習初期重みをロードする。前回の学習済み重みからの追加学習ではない。

best/final各々を41点T=1..131072、各256例、seed12345、BF16重みで評価。
計492セルの予測と正解を保存し、前回の同じタスク・checkpointの評価正解列との一致も検査する。
bestは訓練中の100-step区間指標による選択であり、長距離評価で最良という意味ではない。
1 seedの比較で、複数要素の相互作用や学習のばらつきは分離しきれない。

## 実行と保存

RAID保存先：
`/mnt/raid0/RecursiveCompressor/experiments/logkv-compression-ablation-20261122/`

- `source/`：凍結ソース。前回とモデル・タスク生成器・trainer・評価器が同一hashであることを確認。
- `initial_model/`：前回と共通の未学習重み。
- `reference/`：前回の全条件ありの評価記録とrun設定をコピーし、hashを固定。
- `exp/{task}/{variant}/`：今回の重み・train_log.jsonl・best.json・evaluation-best/final.json。
- `run-{variant}-{task}.log`：各GPU workerのログ。
- `preflight.json` / `run.json`：最新の事前検証・本実行状態。
- `analysis/comparison.json` / `README.md` / `comparison-best.png` / `comparison-final.png` / `review.json`：完了後の比較と監査。

制御コードは`exp/copying/compression_ablation.py`。共通訓練・評価を
`compression_campaign.py`から利用し、各GPUを別プロセスに割り当てる。
各workerは終了時に設定・初期重み・保存重み・評価結果を監査し、全workerの終了後にCPUで比較する。
設定・重み名・run設定の差分も検証し、変更可能な3フラグ・run名以外が前回と異なれば停止する。
既存runの上書き、失敗時の自動リトライはしない。

事前検証は全6 GPUで各300 steps、最大T2028のforward/backward、
best/finalをT3/16/65各8例で評価。最も遅いGPUの計測から15%余裕と評価1時間を加える。
7.5時間未満の見積もりの場合だけ本実行を開始し、事前検証開始から7.5時間で停止する。
8時間以上が見込まれる場合は、GPU枚数とは別に従来の時間条件に従って確認する。

```bash
# 空の新しい保存先で準備する
uv run --no-sync python -m exp.copying.compression_ablation --phase prepare \
  --root /mnt/raid0/RecursiveCompressor/experiments/logkv-compression-ablation-NEW

# 上記root/sourceを作業ディレクトリにして実行する
/home/myxy/RecursiveCompressor/.venv/bin/python -m exp.copying.compression_ablation \
  --phase preflight --root /mnt/raid0/RecursiveCompressor/experiments/logkv-compression-ablation-NEW
/home/myxy/RecursiveCompressor/.venv/bin/python -m exp.copying.compression_ablation \
  --phase run --root /mnt/raid0/RecursiveCompressor/experiments/logkv-compression-ablation-NEW
```

## 検証・実行経過

- CPU：70 passed。3条件がそれぞれ1要素だけを変更すること、固定減衰と固定0の区別、
  両タスクの実際の小規模訓練・保存config、独立した圧縮参照を含む。
- 全6条件の事前検証成功。300 stepsは40.34〜47.61秒、最大割当は約11.8〜12.2 GiB。
  6 GPUを同時使用した計測から、評価を含む余裕込み見積もりは約3.53時間。
- **2026-11-22 02:05 JSTに全6実験の本訓練を開始**。supervisor PID 2430469。
  6件すべてで最初の100-step指標が事前検証と完全一致し、保存configも予定条件と一致した。
  04:25 JSTに訓練・最終評価・自動集計が完了した。
- 終了後の独立監査も成功。6件の50k完走、best選択、条件が1要素だけ異なること、
  固定ソース・初期重み・保存重みhash、492セルの予測再集計、前回の正解列と比較表との一致を確認。
- [事前検証記録](experiments/logkv-compression-ablation-20261122/preflight.json)、
  [起動時点の状態](experiments/logkv-compression-ablation-20261122/run.json)、
  [初期指標・設定の確認](experiments/logkv-compression-ablation-20261122/launch-review.json)、
  [ソース・比較データmanifest](experiments/logkv-compression-ablation-20261122/manifest.json)。
  ローカルのrun.jsonは起動時のスナップショット。最新状態はRAID側を参照する。
