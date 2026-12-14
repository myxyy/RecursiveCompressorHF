# Mamba2 → Conv → LogKVを2段重ねる比較（2026-12-02）

ユーザー依頼により、[前回の交互配置](mamba2-logkv-interleaved.md)へLogKV標準の幅4 Convを追加して再実験した。
各段はMamba2残差ブロック → CausalConv残差ブロック → LogKV Attention残差 → FFN残差。
追加Convは `x + SiLU(depthwise Conv4(RMSNorm(x)))`。Mamba2内蔵Conv4も維持する。
最終normalization・共有embedding/head・Mamba2/LogKV各2層は前回と同じ。

**2026-12-02 18:05 JSTに両タスクが正常完了**。事前測定開始15:36から2時間29分37秒。
本訓練は15:38開始、Copyingは18:01、Selectiveは18:05に評価まで終了した。
各50,000 steps・4 checkpoint・全164評価セルの独立監査に成功し、全GPUの解放を確認した。

## 結果

**追加Convで中距離のCopying / Selective Copyingが改善したが、長距離の完全コピーには至らなかった。**
特にSelectiveのT8192完全一致は、bestで1→173/256、finalで1→73/256に改善した。
一方、Selectiveのfinalでは訓練範囲内の第7桁に誤りが増え、bestより精度が低い。

bestはCopying42,900 step、Selective47,900 step。finalは両方50,000 step。
下表は完全一致数/256。各セルはbest / finalで、評価結果によるcheckpointの選び直しはない。

### Copying

| T | Convあり 完全一致 | Convなし 完全一致 | Convあり 桁精度 best / final |
|---:|---:|---:|---:|
| 2,048 | 256 / 256 | 256 / 256 | 100.00 / 100.00% |
| 4,096 | 243 / 230 | 141 / 170 | 99.49 / 98.98% |
| 6,144 | 73 / 108 | 3 / 18 | 92.81 / 92.27% |
| 8,192 | 41 / 15 | 0 / 1 | 91.37 / 73.52% |
| 16,384 | 13 / 0 | 0 / 0 | 74.96 / 55.12% |
| 131,072 | 0 / 0 | 0 / 0 | 44.61 / 55.70% |

bestはT3072までの全30点で完全一致100%。finalはT2048まで全29点で100%、T3072は254/256。
LogKV単体の過去参照はT131072まで全点100%で、今回もその水準には届かない。

T131072のfinal桁精度はConvなし36.45%→Convあり55.70%へ改善した。
第1・2・6桁の保持が改善する一方、第3・7〜10桁は依然弱い。

| 桁位置 | Convなし final 正解数 | Convあり best 正解数 | Convあり final 正解数 |
|---:|---:|---:|---:|
| 1 | 39 | 243 | 256 |
| 2 | 37 | 256 | 253 |
| 3 | 29 | 25 | 21 |
| 4 | 256 | 256 | 256 |
| 5 | 256 | 256 | 252 |
| 6 | 211 | 106 | 252 |
| 7 | 37 | 0 | 34 |
| 8 | 22 | 0 | 35 |
| 9 | 27 | 0 | 36 |
| 10 | 19 | 0 | 31 |

各256例。Convありbestでは第7〜10出力が全例blank（0）。finalでは第7・8・10出力が
それぞれ全例2・4・2となっており、固定値へ偏る現象は残る。
またbestよりfinalの長距離桁精度が良い一方、T8192などではbestの方が良く、
訓練指標によるbestが全距離で最良という意味ではない。

![Copying比較](experiments/mamba2-logkv-interleaved-conv-20261202/results/copying/comparison.png)

### Selective Copying

| T | Convあり 完全一致 | Convなし 完全一致 | Convあり 桁精度 best / final |
|---:|---:|---:|---:|
| 2,048 | 256 / 226 | 256 / 256 | 100.00 / 98.83% |
| 4,096 | 255 / 197 | 239 / 238 | 99.96 / 97.70% |
| 6,144 | 243 / 150 | 33 / 33 | 99.34 / 95.16% |
| 8,192 | 173 / 73 | 1 / 1 | 95.31 / 89.41% |
| 16,384 | 2 / 0 | 0 / 0 | 61.72 / 58.36% |
| 131,072 | 0 / 0 | 0 / 0 | 22.07 / 19.34% |

bestでもT2・4・7・9・16では各1例の誤りがあり、短距離の全点完全解ではない。
finalのT2048では第7桁のみ226/256、他9桁は全例正解。bestは同じ評価例で全桁正解している。
T8192でも第7桁の正解数が209→115に低下し、訓練終盤に特定位置の精度が悪化した。
最終100-step訓練区間は完全一致99.14%、EMA lossはbestの4.74e-6から5.48e-4へ上昇。
これは観測された精度低下であり、原因を過学習と断定しない。

T131072のfinal桁精度はConvなし16.25%→19.34%と改善したが、LogKV単体の48.24%に届かない。
第1桁は0/256、第10桁は114/256と、Selectiveにも位置による偏りが残っている。

![Selective比較](experiments/mamba2-logkv-interleaved-conv-20261202/results/selective-copying/comparison.png)

### 解釈

共通初期重み・学習データ順・設定を揃えた今回の比較では、LogKV直前Convを追加する効果が見られた。
Mamba内蔵Convがあっても、LogKV直前Convの役割が完全に重複するとは限らないことを支持する結果である。
ただし、符号化・圧縮・読み出しのどこが改善したかは内部状態を測定しておらず未確定。
各条件1 seedでGPU演算も非決定論的なため、一般的な優位性は未確定。
桁の偏りと長距離の失敗は残り、短距離のfinal精度低下もあるので、一律の改善とは解釈しない。

## 比較条件

- `--arch mamba2-logkv --hybrid-layout interleaved --conv-kernel-size 4`。
- LogKVはlast Query、Attention重み付きKey/Value、固定減衰`-i log C`、C4、8 heads、d512、FF1024。
  gate/self-slotあり、phase・K/V norm・amplifyなし。
- Mamba2はd_state128、d_conv4、expand2、headdim64、scan chunk256。上流revisionを固定。
- 9,227,360 parameters（前回9,221,216から6,144増加）。
- 固定10桁、seed0、各50,000 steps、batch64、T=1..2028 loguniform、全位置CE、AdamW lr3e-4、warmup1000。
- best/finalをT=1..131072の41点、各256例、seed12345、BF16重みで評価。合計164セル。
- bestは訓練区間指標で選択し、評価距離ごとの選び直しはしない。

初期化では、Convなしモデルの全共通パラメータを初期化した後に追加Convを初期化する。
追加Convの初期化が呼び出し元の乱数状態を進めないようにし、前回の凍結ソースから再構成した
seed0の共通初期重みとbit一致することを確認した。学習データは別の固定seedのGeneratorを使用。
[初期化監査](experiments/mamba2-logkv-interleaved-conv-20261202/initialization-review.json)。
ただしGPU演算は決定論モードに固定していない。各条件1 seedで、結果の一般性は未確認。

## 実行・成果物

保存先：`/mnt/raid0/RecursiveCompressor/experiments/mamba2-logkv-interleaved-conv-20261202/`。
GPU0でCopying、GPU1でSelective Copying。前回の完了済みrunは変更しない。

```bash
uv run --no-sync python -m exp.mamba2_logkv.launch_interleaved \
  --conv-kernel-size 4 \
  --root /mnt/raid0/RecursiveCompressor/experiments/mamba2-logkv-interleaved-conv-NEW
```

300-step事前訓練と8例×41点の推論を通過し、所要時間見積もりが既存campaignの範囲内なら
50k本訓練 → best/final評価 → 予測再集計・ソース/状態の監査へ自動移行する。
既存の7時間上限・失敗時の自動再試行なしを継続。
モデル/expソースは各taskの`source/`に固定し、設定・初期化・結果を新しい保存先へ記録する。

- 全体の状態：`suite.json`。
- 各task：`preflight.json`、`campaign.json`、`train.log`。
- 各taskの`results/best.json` / `final.json`：全予測、正解、桁別誤り、margin、checkpoint hash。
- 比較対象：前回Convなし交互配置、直列配置、LogKV単体。桁別の保持傾向も比較する。

## 検証・進捗

- 44 tests passed。Convあり/なし、直列/交互について、分割推論・勾配・状態非破壊・保存復元・生成を検証。
- GPU FP32/BF16/autocastのforwardとstreamingの一致、実際のMamba→Conv→LogKV呼び出し順を検証。
- 評価器をConv履歴付き状態に対応させ、履歴サイズと不要な入力ストレージを保持しないことを検査。
- 初期化監査成功。両タスクの300-step訓練・8例×41点評価も完走。
- 前回との差は追加Convとパラメータ数のみ：[設定照合](experiments/mamba2-logkv-interleaved-conv-20261202/condition-review.json)。
- supervisor PID 78838の実験は完了（Copying PID 79376、Selective PID 79374も終了）。
  評価を含む余裕込み見積もりは約3.58 / 3.63時間。
- [Copying起動記録](experiments/mamba2-logkv-interleaved-conv-20261202/copying/campaign.json) /
  [Selective起動記録](experiments/mamba2-logkv-interleaved-conv-20261202/selective-copying/campaign.json)。
  これらは起動時snapshotとして保持。完了時点の記録はresults配下に別途保存した。
- [独立監査](experiments/mamba2-logkv-interleaved-conv-20261202/results/review.json)は全164セル成功。
  全予測からの指標・桁別誤り再集計、checkpoint・固定ソース・上流コードhash、best選択、
  正解列とSelectiveの配置再生成、過去4構成との対応、Conv履歴を含む状態サイズを確認した。
- [Copying全82セル](experiments/mamba2-logkv-interleaved-conv-20261202/results/copying/metrics.json) /
  [Selective全82セル](experiments/mamba2-logkv-interleaved-conv-20261202/results/selective-copying/metrics.json) /
  [桁別診断](experiments/mamba2-logkv-interleaved-conv-20261202/results/digit-diagnostics.json)。
  全予測はresults各task配下のbest/final.json.gzに保存。RAID原本は変更していない。
- 両タスクの`preflight_replay_exact`はfalse。事前測定と本訓練は同条件だが、GPU演算のbit一致はない。

完了後の独立監査・比較グラフは、次のコマンドで再生成できる。
前回Convなし・直列版・LogKV単体・Mamba2単体との正解列を照合し、桁別誤りも保存する。

```bash
uv run --no-sync python doc/experiments/mamba2-logkv-interleaved-conv-20261202/analyze_completed.py \
  --root /mnt/raid0/RecursiveCompressor/experiments/mamba2-logkv-interleaved-conv-20261202
```
