[English](README_en.md) | 日本語

# RecursiveCompressor / LogKV

コードは用途別のパッケージへ整理しました。以下のコマンドはリポジトリルートで実行します。旧パスとの対応と過去の実験の再現方法は[ディレクトリ構成](doc/repository-layout.md)を参照してください。

各方式の比較と再現用commitは[実験記録一覧](doc/logkv-experiments.md)にまとめています。
標準CausalConvでの[可変桁実験](doc/logkv-variable-memory.md)も完了しました。可変桁で学習したCopyingは
10桁・T=131,072で238/256例が完全一致しましたが、32・64桁は全評価セルで完全一致に届きませんでした。

2026-09-14、各LogKVBlockのattention前に幅4のCausalConvを加え、位置埋め込みを使わない構成を標準に採用しました。
新規訓練CLIはConv幅4・gate/self slot有効が既定です。`--conv-kernel-size 0`でConvを無効化できます。[実装・比較実験](doc/logkv-causal-conv.md)を参照してください。
位置埋め込みなし・固定10桁の評価では、CopyingはT=131,072までの全41点で各256/256例が完全一致しました。
追加のT=16,777,216でも8例中8例が完全一致しました（固定10桁、学習seedは1個）。
Selective Copyingも改善しましたが、評価した最長距離T=131,072での完全一致は未達です。

階層的なkv圧縮による独自アーキテクチャ **LogKV** の言語モデル実装です。

![LogKVのKVキャッシュ構造（重複なし）](logkv-refine.drawio.png)

## アーキテクチャ（LogKV）

LogKVは、系列をチャンク（C=chunk_size）単位で再帰的にattentionプーリング圧縮し、各クエリ位置が各階層の**現在チャンク内の完成済み部分だけを、単一のsoftmaxで参照**するattention機構です。過去全体を重複も欠落もない区間に分割し、各階層で最大C−1個のkvスロットを使います。例えばC=4の位置4では要約0〜3だけ、位置5では要約0〜3とトークン4を参照します。

- 受容野は全系列、attentionあたりのkv数は O(C·log L)
- 逐次推論の隠れ状態も O(C·log L·d)（系列長に対して対数）。各階層では未完成チャンクだけを保持します
- `forward` / `step`（隠れ状態持ち回りの任意長チャンク処理）/ `predict`（1トークン）が fp64 で機械精度一致するよう実装・テストされています
- `predict`は1トークン専用経路で、キャッシュを直接参照し、完成したチャンクだけを圧縮します。HF `generate()`のキャッシュ付きdecodeにも自動適用されます。[速度比較・数値精度](doc/logkv-fast-predict.md)

標準構成は以下の要素からなります（検証記録は [doc/logkv.md](doc/logkv.md)）:

| 要素 | 内容 |
|---|---|
| レベル減衰 | レベルiのロジットに −i·log C。従来の粗い階層へのペナルティを維持。重複除去後の有効性は再検証予定 |
| CausalConv | 各Blockのattention前に幅4のdepthwise causal convolution残差を追加。位置埋め込みは使用しない |
| マルチヘッド | ヘッドをバッチ次元に折り畳んで適用 |
| Gated attention | sigmoid(W_g x) を各ヘッドのattention出力に乗算 |
| Self slot | クエリ自身のトークンのk/vを1スロット追加（通常のcausal maskと同じ意味論）。softmaxに「聞かない」逃げ場を与え勾配を安定化 |

言語モデル（LogKVLM）は `Embedding → LogKVBlock × num_layers → RMSNorm → Linear` で、HuggingFaceの `PreTrainedModel` を継承しています（`save_pretrained` / `from_pretrained` / `generate` 対応）。

**従来の2階層の位置埋め込みを用いた重複なし構造の実験（Copyingの記憶長M=10固定）では、訓練ホライズン2,028に対し、CopyingのT=131,072までの全41評価点で完全一致率100%**を確認しました（各256例、best/finalとも）。そのfinalチェックポイントによる追加のT=16,777,216でも8例中8例が完全一致しました。これは過去の構成での結果であり、実験ブランチの代替位置表現で達成した結果ではありません。一方、同条件の旧構造との比較ではSelective Copyingの精度が低下しています（[実験詳細](doc/logkv-refine-experiments.md)、学習seedは各条件1個）。新構造のLM生成品質は未評価です。旧チェックポイントの重みは読込可能ですが、新構造での出力は変わります。

2026-09-13、位置表現の調整は一旦区切りとし、mainの既存アーキテクチャでの訓練へ戻る方針としました。
実験ブランチからはドキュメント・結果・実験コードのみを取り込み、モデル・設定・訓練CLIは変更していません。
[Copying](doc/logkv-aligned-rope.md)・[Selective Copying](doc/logkv-aligned-selective.md)を含む
[全実験の一覧と再現方法](doc/logkv-experiments.md)を参照してください。
位置表現の実験専用フラグはmainでは利用できません。

2026-09-14、位置埋め込みを無効にした[2層の再評価](doc/logkv-no-position-main.md)と
[3層との比較](doc/logkv-no-position-3layer.md)が完了しました。3層化で短～中距離Copyingと
Selective Copyingの桁精度は改善しましたが、Copyingの長距離完全一致は回復せず、
長距離の桁精度は低下しました（固定10桁、各50k steps、各構成1 seed）。

## セットアップ

```bash
uv sync
cp .env.example .env
# .env の DATA_DIR を編集（データセット・チェックポイントの保存先）
```

## 使い方

### 学習（DDPデータ並列）

```bash
uv run torchrun --nproc_per_node=6 --module training.train_logkv \
    --run-name myrun --conv-kernel-size 4 --gated-attention --self-slot
```

混合精度（fp32マスター重み + bfloat16 autocast）、Muon（隠れ層の2D重み）+ AdamW の2段オプティマイザで学習します。attention部はonline softmax + activation checkpointingでVRAMを削減しています。

学習データはHuggingFaceから自動ダウンロードされ、トークナイズ済みキャッシュ（numpy memmap）が `$DATA_DIR/hf_cache/mmap/ctx{context_length}/` に保存されます。チェックポイントは `$DATA_DIR/checkpoints_logkv/{run-name}/` に保存され、`--resume latest` で再開できます（消費済みデータをスキップして継続、`--max-steps` は絶対ステップ数）。1000ステップごとに日本語プロンプトからのサンプル生成が `samples.log` に記録されます。

#### 学習中の制御

```bash
just pause          # 一時停止（プロセス維持・GPU idle）
just resume         # 再開
just save-and-exit  # チェックポイント保存して終了 → --resume latest で再開
```

### 学習（パイプライン並列）

1つのLogKVモデルの層を複数GPUへ分割する場合は`training/train_logkv_pipeline.py`を使います。

```bash
uv run torchrun --standalone --nproc_per_node=6 --module training.train_logkv_pipeline \
    --run-name pipeline-base --batch-size 12 --n-microbatches 12 --grad-accum 2 \
    --stage-layer-split 2,2,3,3,3,3
```

この例の有効バッチは24（GPU数は掛けません）。checkpointごとに通常のLogKV形式の
`$DATA_DIR/checkpoints_logkv_pipeline/pipeline-base/checkpoint-{step}/model`を保存するため、
`python -m inference.predict_stream --model-dir`へそのパスを指定できます。
再開・層分割・メモリ要件は[パイプライン訓練の説明](doc/logkv-pipeline.md)を参照してください。

通常のDDP版とpipeline版の両方で、以下を追加すると区間直後のQuery・Key平均・固定増幅で訓練できます。

```text
--compression-query next --compression-key mean --level-amplify
```

既定は従来の区間末尾Query・AttentionによるKey圧縮・固定減衰です。
既存モデルから方式を変更する場合は、新しいrun名でpipelineの`--start-checkpoint`と組み合わせます。
[訓練コマンド・設定の保存と再開・検証方法](doc/logkv-compression-options.md)を参照してください。

### Copying / Selective Copyingの比較実験

全実験は完了し、best/finalの予測・設定・重み・固定ソースを監査済みです。
各条件1 seedで、過去の標準構成とは実装revisionが異なる点に注意してください。

| 構成 | 評価セル数 | 主な結果・記録 |
|---|---:|---|
| next Query・mean Key・増幅 | 164 | [短〜中距離のSelective改善と長距離保持の低下](doc/logkv-next-mean-amplify.md) |
| 上記の3要素を一つずつ除去 | 492 | [平均Keyを除くと長距離の桁保持が改善](doc/logkv-compression-ablation.md) |
| next・mean・amplifyをそれぞれ単独で有効化 | 492 | [next単独のCopyingはT131072まで全評価点で完全一致100%](doc/logkv-compression-singletons.md) |
| `(Mamba2 → LogKV) × 2` | 164 | [Selectiveの中距離改善、一部の桁に偏る長距離保持](doc/mamba2-logkv-interleaved.md) |
| `(Mamba2 → Conv → LogKV) × 2` | 164 | [Selective T8192でbest173/final73例の完全一致、長距離の偏りとfinalの短距離低下は残存](doc/mamba2-logkv-interleaved-conv.md) |

複合モデルは`--arch mamba2-logkv --hybrid-layout interleaved`で選択します。
LogKV直前のConvは既定で無効、`--conv-kernel-size 4`で追加できます。
Mamba2内蔵のConvはどちらの構成でも有効です。重み・大容量成果物はRAIDに保持し、
リポジトリには実験条件・比較表・グラフ・監査コードと記録を保存しています。

### テキスト生成

```bash
# 1回生成
uv run python -m inference.predict_logkv --model-dir $DATA_DIR/checkpoints_logkv/myrun/checkpoint-5000/model \
    --max-new-tokens 1024 --temperature 0.7 --top-p 0.9 "日本の首都は"

# 対話的にストリーム生成（config.json からアーキテクチャを自動判別）
uv run python -m inference.predict_stream --model-dir /path/to/checkpoint \
    --context-length 4096 --temperature 0.7 --top-p 0.9
```

ストリーム生成中は端末最下行に `128 tokens | 42.50 tok/s | 3.0s` のようなステータスバーを表示します。
トークン数は今回の入力プロンプトを除いた生成分（非表示のEOS等も含む）、tok/sはプロンプト処理を含む
生成開始からの平均速度です。入力ごとにリセットし、終了・Ctrl+C時は従来の最終集計を残します。
`--no-status-bar`で無効化できます。リダイレクト時や`TERM=dumb`ではバーを表示しません。

対話中に`ignore-eos on`を入力するとEOSを生成候補から除外し、長さの上限またはCtrl+Cまで生成します。
`ignore-eos off`で解除、`ignore-eos`だけで現在値を確認できます（既定off、起動時は`--ignore-eos`）。
`stop-on-eos off`はEOSの生成を許したまま停止を無効にする設定です。
`ignore-eos on`の間はEOSの除外が優先され、offに戻すと元の`stop-on-eos`設定が適用されます。

`chat_server.py`と同じ方式の反復ペナルティも指定できます。
対話中に`penalty-add 0.5`、`penalty-decay 0.9`のように設定し、値を省略すると現在値を表示します。
起動時の`--penalty-add 0.5 --penalty-decay 0.9`にも対応します。
生成トークンごとに全ペナルティを`penalty-decay`倍し、出たトークンに`penalty-add`を加算して、
次回の温度調整前のlogitから引きます。入力プロンプトとEOSには加算しません。
加算量は0～2（0で無効）、保持率は0～1（0で直前トークンのみ、1で減衰なし）、両方の既定値は0です。
各プロンプトでペナルティ履歴をリセットします。`ignore-eos`と併用できます。

### テスト・基礎実験

```bash
uv run pytest tests/logkv/test_logkv.py tests/logkv/test_logkv_lm.py -v   # LogKV（fp64機械精度の等価性検証を含む）
uv run pytest tests/legacy/test_lm.py -v                       # 旧アーキテクチャ

# Copy Memory Problem / Selective Copying（長距離記憶の基礎検証）
uv run python -m exp.copying.train --arch logkv --conv-kernel-size 4 --gated-attention --self-slot \
    --run-name myrun --t-dist loguniform
uv run python -m exp.copying.evaluate --run-name myrun --max-t-exp 17
uv run python -m exp.selective_copying.train --arch logkv --run-name selective --t-dist loguniform
uv run python -m exp.selective_copying.evaluate --run-name selective --max-t-exp 17
```

Mamba-2による固定10桁Copyingの比較用に、`--arch mamba2`を追加しました。
公式実装への依存は`uv sync --extra mamba2`で導入します。50k-stepの比較評価は完了し、
Mamba-2は評価したT≤3,072の全点で完全一致、T=131,072ではbest/finalとも0/256でした
（同じ評価例のLogKVは256/256）。[実装・比較結果](doc/mamba2-copying.md)。
同じMamba-2による[Selective Copying比較](doc/mamba2-selective-copying.md)も完了しました。
best/finalとも評価したT≤2,048で全例完全一致し、標準LogKVを大きく上回りました。
一方、T=131,072では両モデルとも完全一致0/256で、桁精度はLogKVが上回りました。

Mamba-2の後段にLogKVを置く[ハイブリッドモデル](doc/mamba2-logkv-hybrid.md)も追加しました。
`--arch mamba2-logkv`で使用できます。両タスクの50k-step比較は完了しましたが、
今回の直列構成ではLogKV単体の長距離Copyingを維持できず、Selective Copyingの外挿改善も得られませんでした。

標準LogKVのCausalConvと入力経路を残す[ゲート付きMamba-2枝](doc/mamba2-logkv-gated.md)を追加し、
両タスクの50k-step比較を完了しました（`--arch mamba2-logkv-gated`）。
Copyingはbest/finalともT4,096まで全評価点256/256ですが、T12,288以降は0/256。
SelectiveはbestがT1,536まで全評価点256/256、T8,192以降はbest/finalとも0/256で、
標準LogKVの長距離Copying維持とMamba-2単体を超えるSelective外挿の両立には至りませんでした。

## ファイル構成

| ファイル | 説明 |
|---|---|
| `models/mamba2/` | 公式Mamba-2を使うCopying比較モデル（optional extra） |
| `models/logkv/attention.py` | LogKVアーキテクチャ本体（`forward`/`step`/`predict`、LogKVBlock） |
| `models/logkv/modeling.py` | 言語モデル LogKVLM（PreTrainedModel継承） |
| `models/logkv/configuration.py` | モデル設定（PretrainedConfig継承） |
| `training/train_logkv.py` | DDPデータ並列学習スクリプト（Muon + AdamW、bfloat16 autocast） |
| `inference/predict_logkv.py` | テキスト生成（LogKV用） |
| `inference/predict.py` / `inference/predict_stream.py` | テキスト生成・対話的ストリーム生成（新旧アーキ自動判別） |
| `data_pipeline/dataset.py` | HFデータセット読み込み・トークナイズ・memmapキャッシュ |
| `tests/logkv/test_logkv.py` / `tests/logkv/test_logkv_lm.py` | LogKVのテスト |
| `exp/copying/`, `exp/selective_copying/` | 長距離記憶の基礎実験一式 |
| `doc/logkv.md` | LogKVの設計・実験の知見まとめ |
| `models/logkv/pipeline.py` / `training/train_logkv_pipeline.py` | LogKVパイプライン並列 |
| `models/recursive_compressor/` / `training/train_pipeline.py` | 旧アーキテクチャ・訓練 |
| `tests/` | モデル・データ処理のテスト |
| `benchmarks/` | 推論速度のベンチマーク |
| `.env.example` | 環境設定例 |

### 旧アーキテクチャ（RecursiveCompressor）

再帰的な圧縮・展開でチャンク間の情報伝達を行う旧実装も残っています: `models/recursive_compressor/attention.py` / `models/recursive_compressor/modeling.py` / `models/recursive_compressor/pipeline.py` / `models/recursive_compressor/configuration.py` / `training/train_pipeline.py`（6GPUパイプライン並列、`uv run torchrun --nproc_per_node=6 --module training.train_pipeline`）。経緯は [doc/copying-memory-branch-changes.md](doc/copying-memory-branch-changes.md) を参照してください。

## 学習データセット

`--dataset-type` で選択:

### `pretrain` (文書データ)
| データセット | 言語 |
|---|---|
| `wikimedia/wikipedia` (20231101.ja) | 日本語 |
| `wikimedia/wikipedia` (20231101.en) | 英語 |
| `hotchpotch/cc100-ja-documents` | 日本語 |
| `JeanKaddour/minipile` | 英語 |

### `instruct` (対話データ)
| データセット | 言語 |
|---|---|
| `shi3z/ja_conv_wikipedia_llama2pro8b_30k` | 日本語 |
| `shi3z/ja_conv_wikipedia_orion14B_100K` | 日本語 |
| `HuggingFaceH4/ultrachat_200k` | 英語 |

データ形式はLlama 2スタイルで、文書は `<s>text</s>`、対話は `<s>[INST]q[/INST]a</s>` （ターンごとにBOS/EOSで囲む）です。長文は context_length 単位で分割し、短文は連結してパッキングすることで PAD による無駄を削減しています（対話データは会話間パッキングなし・応答のみloss）。

## モデルパラメータ（LogKV標準構成）

| パラメータ | 値 |
|---|---|
| d_model | 1024 |
| num_heads | 8 |
| d_ff | 3072 |
| chunk_size | 4 |
| num_layers | 16 |
| context_length | 2048 |
| phase_emb | 無効 |
| conv_kernel_size | 4 |
| self_slot | 有効 |
| gated_attention | 有効 |
| optimizer | Muon (2D hidden) + AdamW (embedding/head/bias/norm/Conv) |
| learning rate | 2e-4（線形warmup 1000） |
| precision | fp32 master weights + bfloat16 autocast |

旧checkpointの設定読込と低水準APIの既定値は互換性のため維持します。`LogKVConfig`で直接標準モデルを作る場合は`conv_kernel_size=4, gated_attention=True, self_slot=True, phase_emb=False`を指定してください。
