# Streaming synthetic tasks

PCFG連続生成とSET/GET対話を、スクラッチ学習したTransformer/LogKVで比較する実験。
条件と結果の説明は[実験記録](../../doc/streaming-synthetic-20261214.md)を参照。
既存の言語モデルや外部tokenizerは必要ない。

## 最小実行

既存のuv環境を使い、リポジトリのrootで実行する。保存先は毎回新しいディレクトリを指定する。
以下は単一モデルの動作確認であり、8000 step・3 seedの本実験とは別条件。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m exp.streaming.train \
  --run-dir /mnt/raid0/RecursiveCompressor/experiments/streaming-smoke-new \
  --task pcfg --arch logkv --seed 0 --steps 200
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m exp.streaming.evaluate \
  --checkpoint /mnt/raid0/RecursiveCompressor/experiments/streaming-smoke-new/final.pt \
  --output /mnt/raid0/RecursiveCompressor/experiments/streaming-smoke-new/eval-free.json \
  --mode free --length 4096 --replicas 4
uv run --no-sync python -m exp.streaming.audit \
  /mnt/raid0/RecursiveCompressor/experiments/streaming-smoke-new/eval-free.json \
  --output /mnt/raid0/RecursiveCompressor/experiments/streaming-smoke-new/audit.json
```

`--task dialogue`でSET/GET、`--arch transformer`で全Attention + RoPEに切り替える。
評価条件は`gold`（正解履歴）、`free`（自己出力）、`corrupt`（一度だけ誤りを注入）。
`corrupt`の注入位置は4096付近なので、回復を見るにはそれを超える評価長が必要。
このREADMEのコマンド例そのものは未実行。各moduleは予備実験と本実験で実行・検証した。

## 6 GPU本実験

`campaign --phase prepare`でソースと条件を固定し、`--phase train`で12学習を起動する。
`eval_campaign --phase prepare`で評価ソースを固定し、`--phase run`で学習完了を待って評価する。
どのコマンドも同じ`--root`を指定する。既存の成果物を上書きして再実行しない。
完全なコマンドと監査手順は実験記録に記載している。

`eval_queue`は今回の実行途中の引き継ぎ用で、`queue-handover.json`等が必要。
通常の再実験は`eval_campaign`から開始できる。

## 検証

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-sync python -m pytest exp/streaming -q
```

`summarize`は全12学習と72評価条件の存在、checkpoint・入力・ソースhash、
独立パーサによる生トークンの再集計を確認する。
`--allow-partial`は進捗確認用であり、未完了を完了として扱わない。

`recovery`、`diversity`、`dialogue_distance`は監査済みの全結果から
誤り回復、周期反復、総履歴長と記憶距離の追加指標を計算する。
詳細は各moduleの`--help`を参照。
