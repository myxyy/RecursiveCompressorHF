# 学習可能な強化係数の検証

[モデルの更新式](../../models/gain_assoc/README.md) · [実験結果](../../doc/experiments/gain-assoc-20261217/README.md) · [前回の比較](../overwrite_assoc/README.md)

リポジトリ直下で実行する。[4層の実験](../stacked_assoc/)の設定・入力のログ、[上書き方式の比較](../overwrite_assoc/)の保存重みと予測、既存の合成課題ジェネレータ、MiniPileのArrowキャッシュを参照する。既定の保存場所は [factory.py](factory.py)、MiniPileは [bytes_data.py](../standalone_assoc/bytes_data.py) にある。元の実験のファイルは読み取り専用で使う。

## 保存済みの結果を再集計

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=/mnt/raid0/RecursiveCompressor/experiments/gain-assoc-20261217
dest=doc/experiments/gain-assoc-20261217
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m exp.gain_assoc.report --root "$root" --dest "$dest"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m exp.gain_assoc.followup --root "$root" --dest "$dest"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m exp.gain_assoc.isolate --root "$root" --dest "$dest"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m exp.gain_assoc.usage --root "$root" --dest "$dest/usage.json"
.venv/bin/python -m exp.gain_assoc.plot --dest "$dest"
```

- [audit.py](audit.py) は共通部分の初期値、学習用の入力・教師の累積SHA-256、更新数、有限性、各時点の係数範囲と共有の有無、保存済み重みとの一致を確認する。コピーの追加学習では最初の60更新の両条件のログも照合する。
- [report.py](report.py) は前回の3方式も再検算する。保存したコピーの回答から正答数を復元し、SET/GETの保留キーの記録、PCFGの距離別件数、MiniPileの文書別損失を照合する。途中の確認には `--tasks bytes --preview --dest /tmp/gain-preview` などを使う。これは主評価のみで、自己生成、追加seed、係数への介入、長時間試験を含まない。
- [replicates.py](replicates.py) はMiniPileのseed 2〜7を7方式で追加学習する。学習入力をリプレイして照合し、比較時には共通の学習seedを単位に対応を保って再標本化する。同じ検証文書を使うため、区間は学習seedによる変動の目安。学習で使った257バイトの完全一致窓がある文書を全seedの和集合で除いた集計も行う。
- [intervene.py](intervene.py) は学習後に係数を1に戻す。両係数をヘッド別に学習した条件では、各層の平均に置き換える介入と、組のままヘッド番号を1つずらす介入も行う。コピーは連結学習後の128問、SET/GETとPCFGは正解履歴、MiniPileは状態を継続した損失を比較する。
- [isolate.py](isolate.py) はMiniPileの両方・ヘッド別、両方・層内共有について、強度だけ、集中度だけを1に戻した場合も検算する。
- [usage.py](usage.py) は同じ層入力・進行量の下で係数だけを変えた場合の書き込み総量と最大スロットへの配分を計算する。MiniPileのvalidation先頭32文書の最大512予測が対象。
- [diagnose.py](diagnose.py) は前回の [長時間試験](../overwrite_assoc/stability.py) を再利用する。丸め補正なし・ありのそれぞれで、長い空白・ランダム記号・同一記号反復のスロットを監視する。
- [delayed.py](delayed.py) と [followup.py](followup.py) は追加のSET/GET試験。1,200更新後の重み、AdamWの状態、乱数状態を保存し、そこから2条件で同じ400更新分を学習して自己生成まで評価する。

## 新しい出力先で再学習

上記のスレッド数を設定し、空の出力先を使う。以下は6 GPUの例。主実験はワーカー数を変えても学習入力や更新数は同じ。今回の計測では追加実験の一部も並行して実行した。GPU演算の順序や丸めにより再学習後の値は変わり得る。

```bash
root=$(mktemp -d /mnt/raid0/RecursiveCompressor/experiments/gain-repeat-XXXXXX)
for worker in {0..11}; do
    CUDA_VISIBLE_DEVICES=$((worker % 6)) .venv/bin/python -u -m exp.gain_assoc.run --root "$root" > "$root/worker-$worker.log" 2>&1 &
done
wait
for seed in {2..7}; do
    CUDA_VISIBLE_DEVICES=$((seed - 2)) .venv/bin/python -u -m exp.gain_assoc.replicates "$seed" --root "$root" > "$root/extra-$seed.log" 2>&1 &
done
wait
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m exp.gain_assoc.isolate --root "$root" --seeds {0..7}
for seed in {0..3}; do
    (
        export CUDA_VISIBLE_DEVICES=$seed
        .venv/bin/python -u -m exp.gain_assoc.delayed "$seed" --root "$root" &&
        .venv/bin/python -u -m exp.gain_assoc.followup --seed "$seed" --root "$root"
    ) > "$root/delay-$seed.log" 2>&1 &
done
wait
```

上の再集計コマンドに、新しい `root` と別の `dest` を指定する。主実験の [run.py](run.py) は完了済みの出力を飛ばす。学習途中のディレクトリは上書きしない。追加seedの学習はログ時点のAdamW状態から再開できる。

## CPUテスト

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m pytest -q exp/{gain_assoc,overwrite_assoc,stacked_assoc,independent_assoc,multihead_assoc,standalone_assoc,ablate_logkv,sync_logkv,phase_logkv,slot_balance,soft_logkv,trace_logkv}
uvx --offline ruff check models/gain_assoc exp/gain_assoc
```
