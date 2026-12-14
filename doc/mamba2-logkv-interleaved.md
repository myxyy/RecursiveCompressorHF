# Mamba2 / LogKV交互配置のCopying実験（2026-12-02）

ユーザー指定の `(Mamba2 → LogKV) × 2` を実装し、Copying / Selective Copyingを再検証した。
以前の[直列モデル](mamba2-logkv-hybrid.md)はMamba2×2 → LogKV×2であり、追加Convは当時もなし。
今回は各Mamba2の残差加算を完了した後に、LogKVのAttention＋FFNブロックを配置する。
最後にMamba backboneのfinal RMSNormを1回適用し、埋め込みと出力重みは共有する。
直列版の段間normalizationは交互版では使用しないため、比較は配置だけの厳密な単一要因比較ではない。

**2026-12-02 15:06 JSTに両タスクが正常完了**。事前測定開始12:44から2時間21分45秒。
本訓練は12:46開始、Copyingは15:02、Selectiveは15:06にbest/final評価まで完了した。
各50,000 steps、全164評価セルを独立に再集計し、全GPUが解放されていることを確認した。

## 結果と解釈

交互配置によりSelectiveの訓練範囲とT4096付近は良好になったが、
**LogKV単体の長距離Copying性能を維持する目標には届かなかった**。
Copyingは直列版より早い距離で完全一致が崩れ、超長距離では一部の桁だけを維持している。

以下は各256例、完全一致数と桁精度。bestは訓練100-step区間の指標で選び、
Copyingは26,300 step、Selectiveは49,900 step。finalはともに50,000 step。

### Copying

| T | 交互 完全一致 best / final | 交互 桁精度 best / final | 直列 完全一致 final | LogKV 完全一致 final |
|---:|---:|---:|---:|---:|
| 2,048 | 256 / 256 | 100.00 / 100.00% | 256 | 256 |
| 3,072 | 239 / 243 | 99.34 / 99.49% | 256 | 256 |
| 4,096 | 141 / 170 | 94.80 / 96.48% | 248 | 256 |
| 6,144 | 3 / 18 | 68.44 / 83.63% | 96 | 256 |
| 8,192 | 0 / 1 | 48.52 / 70.23% | 2 | 256 |
| 131,072 | 0 / 0 | 37.27 / 36.45% | 0 | 256 |

bestはT≤2048の全29点で完全一致100%。finalはT4の1例だけ誤り、他のT≤2048は100%。
T131072の桁精度は直列finalの11.41%から36.45%に上昇したが、均等な改善ではない。
finalの各桁正解数は `[39, 37, 29, 256, 256, 211, 37, 22, 27, 19] / 256`。
bestも第4・5桁は256/256、第6桁は250/256で、それ以外の保持は弱い。
**一部の位置の数字が長距離でも出力に残っている**ことは確認できるが、
10桁全体の順序記憶や、どの層・状態が情報を保持したかまでは確定していない。

![Copying比較](experiments/mamba2-logkv-interleaved-20261202/results/copying/comparison.png)

### Selective Copying

| T | 交互 完全一致 best / final | 交互 桁精度 best / final | 直列 完全一致 best / final | LogKV 完全一致 final |
|---:|---:|---:|---:|---:|
| 2,048 | 256 / 256 | 100.00 / 100.00% | 256 / 205 | 30 |
| 3,072 | 255 / 255 | 99.96 / 99.96% | 240 / 138 | 29 |
| 4,096 | 239 / 238 | 99.26 / 99.18% | 191 / 88 | 11 |
| 6,144 | 33 / 33 | 77.85 / 78.05% | 67 / 11 | 19 |
| 8,192 | 1 / 1 | 55.39 / 55.51% | 23 / 2 | 11 |
| 131,072 | 0 / 0 | 16.21 / 16.25% | 0 / 0 | 0 |

best/finalともT≤2048の全29点で完全一致100%。直列版で見られたbestからfinalへの
短距離性能低下は今回は見られず、T4096のbest同士の比較でも191→239/256に改善した。
一方、T6144以降では直列bestを下回り、T131072の桁精度も直列18.52%、LogKV48.24%に届かない。
Mamba2単体との比較でも、T4096ではfinalで238対216/256だが、T8192は1対19/256。
交互配置が一貫して優れる結果ではない。

![Selective比較](experiments/mamba2-logkv-interleaved-20261202/results/selective-copying/comparison.png)

### 比較の限界

学習seedは各1個。直列版・単体モデルは過去revisionの参照で、モデル規模・正規化・Convの配置も異なる。
評価正解列とSelectiveの数字配置位置は再生成して一致を確認したが、構成差の原因を一つに特定する比較ではない。
今回の結果は「交互配置で短〜中距離のSelectiveが改善する部分はあるが、長距離の完全コピーには至らず、
Copyingでは特定の桁だけが残る」と解釈する。内部状態への介入や追加訓練は実施していない。

## 設定

- CLI：`--arch mamba2-logkv --hybrid-layout interleaved --mamba-num-layers 2 --num-layers 2 --conv-kernel-size 0`。
- `hybrid_layout`の既定は`serial`。既存checkpointの動作は維持。交互版は両ブロック数が等しい場合のみ許可。
- LogKV：d512、FF1024、8 heads、C4、Query=last、Key=attention、固定減衰 `-i log C`。
  gate/self-slotあり、phase・K/V norm・amplifyなし。LogKV側の独立Convはなし。
- モデル全体：9,221,216 parameters。
- Mamba2：公式の固定revisionを継続使用、d_state128、d_conv4、expand2、headdim64、scan chunk256。
- 固定10桁、seed0、50,000 steps、batch64、T=1..2028 loguniform、全位置CE、AdamW lr3e-4、warmup1000。
- best/final各41点、T=1..131072、各256例、評価seed12345、BF16重み。計164評価セル。
- bestは訓練区間の指標で選択。評価距離ごとの選び直しはしない。

## 実行

保存先：`/mnt/raid0/RecursiveCompressor/experiments/mamba2-logkv-interleaved-20261202/`。
GPU0でCopying、GPU1でSelective Copyingを並列実行した。他4 GPUは本実験では使用しない。
ユーザーは全GPU利用を許可しているが、2タスクを独立した各1 GPUで実行するため2台を使用する。

```bash
uv run --no-sync python -m exp.mamba2_logkv.launch_interleaved \
  --root /mnt/raid0/RecursiveCompressor/experiments/mamba2-logkv-interleaved-NEW
```

各タスクの300-step事前測定と8例×41点の推論検証を通過すると、50k本訓練とbest/final評価へ進む。
既存campaignの事前時間見積もり・7時間の実行上限を継続し、失敗時は自動再試行しない。
各タスクの`source/`へソースを固定し、旧実験のcheckpoint・記録は変更しない。
`preflight.json`に実測・環境・ソースhash、`campaign.json`に訓練/評価/完了状態、
`results/best.json`と`final.json`に全予測・正解・桁別誤り・margin・重みhashを保存する。
評価後は予測から指標を再集計し、best/finalの正解列・状態サイズ・固定ソースの整合性を監査する。
全体状態はルートの`suite.json`を参照する。

## 検証・状況

- 複合モデルテスト：12 passed。直列/交互のCPU分割推論・勾配・非破壊状態更新・保存復元・生成、
  GPU FP32/BF16/autocastでforwardとstreamingの一致、FP32勾配、実際の呼び出し順を検証。
- GPU実行は既存RAIDのTritonキャッシュとPython3.12開発ヘッダーを使用。
- 共通CLI・実験ランナー回帰：26 passed。合計38 passed。
- 両タスクの300-step事前訓練と8例×41点の評価が完走。実モデルの標準圧縮・減衰も確認済み。
  [設定監査](experiments/mamba2-logkv-interleaved-20261202/configuration-review.json)。
- supervisor PID 7574の実験は完了。Copying PID 8176、Selective PID 8142も終了済み。
  事前測定による余裕込み見積もりはそれぞれ約3.44 / 3.49時間。
- [Copying起動記録](experiments/mamba2-logkv-interleaved-20261202/copying/campaign.json) /
  [Selective起動記録](experiments/mamba2-logkv-interleaved-20261202/selective-copying/campaign.json)。
  これらは起動時snapshotで、最新状態と完了結果はRAID側の状態ファイルを参照。
- [独立監査結果](experiments/mamba2-logkv-interleaved-20261202/results/review.json)と
  [監査コード](experiments/mamba2-logkv-interleaved-20261202/analyze_completed.py)。
  固定ソース・Mamba上流コード・4 checkpointのhash、best選択、164セルの全予測・桁別誤り・margin、
  評価seedから再生成した正解とSelective配置、過去3モデルとの対応、状態サイズを検査した。
- [Copying全82セル](experiments/mamba2-logkv-interleaved-20261202/results/copying/metrics.json) /
  [Selective全82セル](experiments/mamba2-logkv-interleaved-20261202/results/selective-copying/metrics.json)。
  全予測は同じresults配下の`best.json.gz` / `final.json.gz`に保存。
  起動時snapshotは保持し、完了時のcampaign記録をresults側に別途保存した。
- 両タスクとも事前測定と本訓練のGPU演算はbit一致していない（`preflight_replay_exact=false`）。
  訓練を決定論モードに固定していないため、同一seedでも完全再現を保証しない。
