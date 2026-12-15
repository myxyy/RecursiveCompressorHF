# PCFG連続生成 / SET・GET人工対話

状態: 2026-12-15、全12学習・72評価条件の監査と結果確認が完了。
重みが同一のbest/finalを共有した実評価は51本。CPUテスト30件と、最終コードによる全72条件の再監査を通過した。

[詳細レポートと比較図](experiments/streaming-scratch-20261214/summary.md)に数値・分母・seed別情報・制約をまとめた。
finalモデルの自己生成について、3学習seed×4系列の件数を合算した結果は次の通り。

| 指標（初期0〜2k → 終盤32k〜64k） | Transformer | LogKV |
|---|---:|---:|
| PCFGの文成立率 | 99.1% → 15.6% | 76.3% → 71.0% |
| SET/GETの回答完全一致率 | 100.0% → 90.3% | 25.5% → 21.7% |

今回の構成では、LogKVはPCFG生成の長さに対する安定性を示した。一方、SET/GETは学習範囲のGET値正答率も26.8%に留まり、状態保持を十分に学べていない。
この対話精度の低さを、長期化による崩壊だけで説明することはできない。
TransformerはPCFGの構造を失った一方で、対話では終盤も約90%のGET正答率を保った。生成の文法と対話の状態保持が異なる課題として現れている。
対話のfinal/freeでは、回答形式の誤りはTransformerが104,796 turn中2件、LogKVが0件だった。終盤32k〜64kでは両者とも0件で、16 tokenでの打ち切りは全評価条件を通じて0件だった。

## 目的

長い正解履歴を読む能力と、自分の出力を履歴に戻しながら動作する安定性を分けて測る。
自然言語の能力や無限時間の動作を保証する実験ではない。

## 保存場所と再現

- コード: `exp/streaming/`
- 予備実験: `/mnt/raid0/RecursiveCompressor/experiments/streaming-pilot-20261214/`
- 本実験: `/mnt/raid0/RecursiveCompressor/experiments/streaming-scratch-20261214/`
- 本実験の `source/` は学習開始前に凍結し、`manifest.json` で全ファイルをSHA256検証する。
- 重み、オプティマイザ、生成トークン、生の対話ログはRAIDに保存する。

```bash
.venv/bin/python -m pytest exp/streaming/test_streaming.py -q
.venv/bin/python -m exp.streaming.campaign --phase prepare \
  --root /mnt/raid0/RecursiveCompressor/experiments/streaming-scratch-20261214
.venv/bin/python -m exp.streaming.campaign --phase train \
  --root /mnt/raid0/RecursiveCompressor/experiments/streaming-scratch-20261214
```

prepare/trainは既存の成果物を上書きしない。別の再実験では新しいrootを指定する。

## 共通モデル・学習条件

- 2層、幅256、4 head、SwiGLU中間幅512、語彙64。
- Conv4、RMSNorm、sigmoidゲート、FFN、射影、埋め込みの構造と初期値を共有。
- LogKVは標準設定: C=4、last query、attention-weighted key、負のlevel bias、self slotあり、phase embeddingなし。
- Transformerは全履歴を保持するcausal SDPA + RoPE(theta=10000)。履歴切り捨てなし。
- これは共通のConv/gateを残したTransformer比較であり、素のTransformerからConvも同時に取り除く比較ではない。
- 同seedでは全パラメータの初期値、名前順に正規化した初期重みハッシュ、入力・教師列のハッシュが一致する。
- 各課題×各architecture×seed 0/1/2 = 12学習。GPU 0–2はTransformer、3–5はLogKV。
- 各laneはPCFG、その後dialogueを学習する。
- 8000 step、batch 16、系列長を256/512/1024/2048から一様選択。
- AdamW、lr=3e-4、warmup 500、cosineで初期値の10%へ、weight decay .01、grad clip 1。
- BF16 autocast、独立したPython RNGによるオンラインデータ生成。
- 明示的な次トークンshift。PCFGは全位置、dialogueはassistant回答と終端だけに損失を適用。
- 500 stepごとに固定した独立データ32系列を検証。bestは検証NLL、finalも保持する。

## PCFG

4種類の括弧と32種類の語を使う、最大深さ4の確率的文法。

読みやすい記号名で書くと、例えば次のような列になる。実際の学習では整数token IDを直接使う。

```text
<A> w0 <B> w1 </B> </A> END <C> w2 </C> END ...
```

- 文の開始では括弧種を一様選択。
- 深さ1–3の本文では語 .45、子の括弧節 .35、節終了 .20。
- 深さ4では語 .80、節終了 .20。
- 開いた括弧に対応する閉じ括弧が必要。最上位を閉じた直後にENDを出す。
- END後は新しい文に移るが、モデルの状態はリセットしない。
- 生成はtemperature=1、top-k制限や文法マスクなし。
- 文法外確率、文法に適合するトークン・文、直前と同一の文、token頻度、未完文長を1024 token窓ごとに記録。
- 不正文の後はENDで検証器だけを再同期する。モデルの履歴は修正しない。
- 生の入力履歴・提案トークンを`.pt`に保存し、後で独立再集計できるようにする。
- gold条件の文成立率は正解履歴についての値なので、モデルの生成品質としては使わない。gold条件では次トークンの文法外確率と違反率を比較する。

深さ上限のため、無制限のスタック容量の検証ではない。まず文法の難しさを固定して履歴長への安定性を見る。

## SET / GET

- 16 key、16 value。初めの16 turnで全keyを明示的に初期化。
- 以後はSET/GETを各 .5、key/valueを一様選択。SETは上書きする。
- `USER SET key value EOT ASSISTANT OK EOT`
- `USER GET key EOT ASSISTANT value EOT`
- 正解状態は環境が管理し、assistantの誤答で更新しない。
- 回答はgreedy。EOTまで生成し、16 tokenで打ち切った場合は失敗として記録。
- 打ち切り後に環境が挿入するEOTはログに明示する。無介入の無限生成と混同しない。
- prompt、target、prediction、実際に履歴へ入れたtoken、挿入終端、履歴長、最終SET/正しい回答からの距離を全turn記録。
- 学習時token accuracyには容易なOK/EOTも含まれる。結論はGET回答の完全一致率を別途集計して判断する。

```text
USER SET k3 v7 EOT ASSISTANT OK EOT
USER GET k3 EOT ASSISTANT v7 EOT
USER SET k3 v2 EOT ASSISTANT OK EOT
USER GET k3 EOT ASSISTANT v2 EOT
```

初期課題は保持対象数を固定した更新頻度一定の会話。古い事実を一度も再提示せず任意の距離だけ保持する能力とは分ける。

## 長時間評価の計画

- best/final、各4系列、総履歴64kまで。PCFGでは各系列64k個の出力を評価。
- gold: 正解の履歴を次入力へ戻す。
- free: 自分の出力を次入力へ戻す。
- corrupt: freeに一度だけ誤りを挿入。PCFGは4096 token位置の不正文法token、dialogueは4096 token以降最初のGETに誤った値。
- user/oracleの乱数seedは50000–50003で、モデル・学習seed・条件間で共有。
- 総履歴長と生成token数を区別し、固定長窓ごとの推移を報告する。
- 回復評価は誤り注入の前後を比較する。初期から課題を学べていないモデルの誤りを長期崩壊と呼ばない。
- `eval_campaign`は各GPUの学習laneが終了するまで待ち、同じGPUで評価を開始する。
- 評価途中で空いたGPUを活用するため、監督処理を`eval_queue`の共有キューへ移行した。実行中の評価プロセスはPIDを引き継ぎ、モデル・乱数seed・評価ソース・条件は変更していない。`queue-handover.json`に引き継ぎを、`handover-v3/`に旧監督処理の状態を保存した。移行後の進捗は`evaluation-status.json`を参照する。
- 評価ソースは`evaluation-source/`に別途凍結し、モデル・データ・学習定義が学習時と同じであることを検証する。
- bestとfinalの全モデルtensorが完全一致する場合だけ生成結果を共有し、`evaluation-index.json`に理由と双方のモデル・ファイルhashを記録する。
- 各評価終了後、独立した括弧パーサ／状態遷移処理で生ログを再集計する。検証済み結果には`-audit.json`を保存する。
- 文成立率・正答数・履歴・誤り注入などは生tokenから再計算する。文法外確率とNLLは評価時のlogitから記録した値で、再監査では有限性と範囲を検証する。全logitを再推論して照合する監査ではない。

```bash
.venv/bin/python -m exp.streaming.evaluate \
  --checkpoint /path/to/run/final.pt --output /path/to/run/eval-free.json \
  --mode free --length 65536 --replicas 4
```

```bash
.venv/bin/python -m exp.streaming.eval_campaign --phase prepare \
  --root /mnt/raid0/RecursiveCompressor/experiments/streaming-scratch-20261214
.venv/bin/python -m exp.streaming.eval_campaign --phase run \
  --root /mnt/raid0/RecursiveCompressor/experiments/streaming-scratch-20261214
```

## 予備確認

- CPUテスト30件: 独立した文法検証、SET/GET正解、shift/mask、同一初期化、因果性、勾配、forward/step/predict整合性、TransformerのKVキャッシュ拡張、3評価条件の入力フィードバック・注入・打ち切り・不正な結果の拒否、GET専用指標と文法外確率、初期値ハッシュの登録順の正規化、回復・反復・記憶距離の集計、評価キューの引き継ぎと重複起動防止、短い評価長における誤り注入境界。
- 4条件を各200 step学習し、有限loss・同seedの同一学習データハッシュを確認。
- 最大設定の2048×16で両モデルのBF16 forward/backward・有限勾配を確認。
- 4条件の1024 token自己生成を行い、独立再集計を通過。
- 両モデルとも1,481,984パラメータ。最大設定のGPU割当ピークはTransformer約1.12GB、LogKV約1.42GB（予備実行、予約メモリは含まない）。
- PCFG検証データ32系列×2048 tokenに対する正解生成器NLLは3.09933475、条件付きentropy平均3.09541052、理論的top-1正答率平均21.4395%。低いtop-1正答率だけで学習失敗とは判断しない。`oracle-validation.json`参照。
- 学習途中のTransformer step7500 / LogKV step5000を保存し、BF16で1025 tokenのforward、分割step、predictを比較。分布KLは約1e-5以下、最大logit差は約0.114。bit単位の一致を主張するものではない。`numerical-preflight/results.json`参照。
- 同じ保存重みで16385 tokenへ延長して比較。forwardとpredictの平均KLはTransformer約2.95e-5、LogKV約1.04e-5。NLLはそれぞれ3.50622/3.50620、3.13244/3.13246で、長い入力のNLL傾向も再現した。単一tokenの最大差はより大きいため、完全な数値一致とはしない。`numerical-preflight/transformer-long.json`、`logkv-long.json`参照。
- 全51実評価と、同一重みの共有を含む全72条件の独立再集計を完了。各4系列・64kまでのログを保存した。

## 学習範囲での検証

`in_domain.py`で各モデルのbest/finalについて、256/2048 tokenの固定検証データ32系列を評価する。
GETの値と終端の正答率を、容易なOK/EOTの正答率から分ける。結果はRAIDの`in-domain.json`、ソースは`in-domain-source/`に保存。
この検証は正解の過去回答を入力するteacher forcingであり、自己生成の対話ではない。

finalモデルのGET値正答率（seed 0/1/2、各2048 token条件で4131問）:

| モデル | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| Transformer | 4129/4131 (99.952%) | 4131/4131 (100%) | 4131/4131 (100%) |
| LogKV | 651/4131 (15.759%) | 1966/4131 (47.591%) | 704/4131 (17.042%) |

LogKVのSET/GETは、この規模・8000 stepの条件では学習範囲でも十分な正答率に達していない。
長時間評価の低い絶対正答率を、すべて長さ外挿の失敗と解釈してはいけない。
学習時間を延ばした場合や別のモデル規模での限界は、今回の実験からは確定しない。

[学習曲線](experiments/streaming-scratch-20261214/training-curves.png)と
[検証NLLのCSV](experiments/streaming-scratch-20261214/training-metrics.csv)を保存した。
曲線の帯は3 seedの最小〜最大。対話側はassistant全tokenのNLLで、GET単独の正答率ではない。
生成に使ったコードは`training-plot-source.py`と`training-plot-manifest.json`に固定している。
RTX 3090での1学習あたりの所要時間は、PCFGがTransformer約14.2〜14.4分・LogKV約20.0〜20.5分、
SET/GETがTransformer約3.8分・LogKV約9.5〜9.7分だった。64k評価と監査の時間は含まない。

## PCFGの誤り注入を解釈する際の制約

4096位置の注入直前のprefixを独立パーサで確認したところ、Transformerはbest/finalとも12系列すべてがすでに不正文だった。
従って、注入後に正しい文が再び現れるまでの時間を、正常動作から単発の誤りへ介入した回復速度として比較することはできない。
この条件では、Transformerの自然発生した文法破綻と注入の影響が重なっている。

LogKVのfinalでは、注入直前のprefixが正常で、controlの次tokenも合法だった系列が8/12あり、8系列すべてが注入後に正しい文を完成した。
その所要token中央値は134.5で、同じ系列のfree controlでは128.0だった。
これは最初の正しい文までの指標であり、その後の持続的な安定性の証明ではない。
詳細は[注入時点の状態を条件にした集計](experiments/streaming-scratch-20261214/pcfg-injection-cohort.json)に保存した。

対話側でも、Transformerでは全系列が同じキーの再質問より先に新しいSETを受け取っており、上書き前の回復を測る有効な再質問が0件だった。
LogKVでは注入対象のcontrol回答が元から正しかった系列が0件だった。
従って、終盤のfree/corrupt正答率が近いことだけから、誤り回復能力があるとは判定しない。

## 最終集計

全12学習・72評価条件（同一重みのbest/final共有を含む）が揃った後、以下の監査・集計を実行した。
集計器はファイルの存在だけでなく、source hash、学習step・token数、best選択、checkpoint、実トークンの再集計、条件の網羅性を検証する。
`--allow-partial`は進捗確認専用で、未完了を成功扱いしない。

```bash
.venv/bin/python -m exp.streaming.summarize \
  --root /mnt/raid0/RecursiveCompressor/experiments/streaming-scratch-20261214 \
  --output doc/experiments/streaming-scratch-20261214/results.json
.venv/bin/python -m exp.streaming.plot_results \
  --input doc/experiments/streaming-scratch-20261214/results.json \
  --output doc/experiments/streaming-scratch-20261214
.venv/bin/python -m exp.streaming.recovery \
  --results doc/experiments/streaming-scratch-20261214/results.json \
  --output doc/experiments/streaming-scratch-20261214/recovery.json
.venv/bin/python -m exp.streaming.diversity \
  --results doc/experiments/streaming-scratch-20261214/results.json \
  --output doc/experiments/streaming-scratch-20261214/diversity.json
.venv/bin/python -m exp.streaming.dialogue_distance \
  --results doc/experiments/streaming-scratch-20261214/results.json \
  --output doc/experiments/streaming-scratch-20261214/distances.json
.venv/bin/python -m exp.streaming.pcfg_cohort \
  --results doc/experiments/streaming-scratch-20261214/results.json \
  --output doc/experiments/streaming-scratch-20261214/pcfg-injection-cohort.json
.venv/bin/python -m exp.streaming.make_report \
  --results doc/experiments/streaming-scratch-20261214/results.json \
  --in-domain /mnt/raid0/RecursiveCompressor/experiments/streaming-scratch-20261214/in-domain.json \
  --recovery doc/experiments/streaming-scratch-20261214/recovery.json \
  --diversity doc/experiments/streaming-scratch-20261214/diversity.json \
  --distances doc/experiments/streaming-scratch-20261214/distances.json \
  --pcfg-cohort doc/experiments/streaming-scratch-20261214/pcfg-injection-cohort.json \
  --output doc/experiments/streaming-scratch-20261214/summary.md
```

曲線は4k tokenごとの値を示し、3学習seedの平均と最小～最大を表示する。帯は信頼区間ではない。
序盤は0～4k、終盤は32k～64kで集計する。goldのPCFG文成立率は比較から除く。
学習内の性能を判定するときは最初の2kまでを別途確認する。0～4kの序盤集計には学習最大長を超える領域も含む。
最終監査と曲線生成は凍結した`queue-source/`を使う`finalize`で完了した。旧`report-source-v2/`とそのmanifestは保持している。
反復・回復・記憶距離の集計には`analysis-source/`、注入前の状態を条件にした集計と最終レポートには`review-source/`を使用した。
数値と比較図を点検し、`validation-source/`の最終監査コードによる全72条件の再監査で、`results.json`と完全に一致することを確認した。
ソフトウェア・GPU・テスト情報は[environment.json](experiments/streaming-scratch-20261214/environment.json)に保存した。

監査修正: 初期の`initial_state_sha256`はstate_dictの登録順に依存し、同一値でもlg/lq等の登録順が異なる2 architecture間では一致しなかった。
全3 seedで全tensorの値が完全一致することを確認し、各runの元ハッシュを初期モデル再生成で検証したうえで、名前順のcanonical hashを比較する方式へ修正した。
元の設定・重み・ハッシュ・学習ソース・評価ソースは変更していない。全12学習の監査はこの修正で通過した。

監査の追加修正: 今後4096付近で終了する短い対話評価にも使えるよう、注入の有無を固定した評価長の閾値ではなく、実際に注入対象GETへ到達したかで検証するようにした。
実験時の凍結ソースは保持し、修正版で今回の64k結果全件を再監査して数値が不変であることを確認した。
